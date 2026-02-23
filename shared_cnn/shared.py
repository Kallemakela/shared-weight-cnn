import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedDepthwiseConv(nn.Module):
    def __init__(
        self,
        in_channels,
        kernel_size,
        n_filters=1,
        stride=1,
        padding=0,
        bias=True,
        return_reshaped=True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.n_filters = n_filters
        self.stride = stride
        self.padding = padding
        self.bias = bias
        self.return_reshaped = return_reshaped

        ndims = len(kernel_size)
        if ndims == 2:
            shape = (n_filters, 1, *kernel_size)
        elif ndims == 3:
            shape = (n_filters, 1, *kernel_size)
        else:
            raise ValueError("kernel_size must be tuple of 2 or 3 ints")

        self.shared_weights = nn.Parameter(torch.randn(*shape))

        if self.bias:
            self.bias_w = nn.Parameter(torch.zeros(in_channels * n_filters))

    def forward(self, x):
        b, c = x.shape[:2]
        is_3d = x.ndim == 5

        if is_3d:
            expanded_w = self.shared_weights.repeat(self.in_channels, 1, 1, 1, 1)
            out = F.conv3d(
                x,
                expanded_w,
                bias=None,
                stride=self.stride,
                padding=self.padding,
                groups=self.in_channels,
            )
        else:
            expanded_w = self.shared_weights.repeat(self.in_channels, 1, 1, 1)
            out = F.conv2d(
                x,
                expanded_w,
                bias=None,
                stride=self.stride,
                padding=self.padding,
                groups=self.in_channels,
            )

        if self.bias:
            out += self.bias_w.view(1, -1, *([1] * (out.ndim - 2)))

        if self.return_reshaped:
            out = out.view(b, self.in_channels, self.n_filters, *out.shape[2:])

        return out
