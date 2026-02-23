import torch
import torch.nn.functional as F

from shared_cnn import SharedDepthwiseConv


def test_shared_depthwise_conv():
    b = 7
    in_channels = 3
    n_filters = 5
    kernel_size = (2, 2)
    h, w = 5, 5
    layer = SharedDepthwiseConv(
        in_channels=in_channels,
        kernel_size=kernel_size,
        n_filters=n_filters,
        return_reshaped=True,
    )
    x = torch.arange(b * in_channels * h * w).reshape(b, in_channels, h, w).float()
    out = layer(x)

    # Expected output shape: batch × channels × (H−k+1) × (W−k+1)
    assert out.shape == (
        b,
        in_channels,
        n_filters,
        h - kernel_size[0] + 1,
        w - kernel_size[1] + 1,
    )

    # Check same weights used across channels
    with torch.no_grad():
        # weights = torch.ones_like(layer.shared_weights)
        # layer.shared_weights = torch.nn.Parameter(weights)
        out = layer(x)
        weights = layer.shared_weights.clone()
        assert weights.shape == (n_filters, 1, *kernel_size)
        for filter_ix in range(n_filters):
            # same filter for all chs
            weight = weights[filter_ix : filter_ix + 1]
            for ch_ix in range(in_channels):
                out_ix = ch_ix * n_filters + filter_ix
                y_ch = (
                    F.conv2d(x[:, ch_ix : ch_ix + 1], weight, bias=None)
                    + layer.bias_w[out_ix]
                )[:, 0]

                out_1 = out[:, ch_ix, filter_ix]

                # torch.set_printoptions(precision=2)
                # torch.set_printoptions(sci_mode=False)
                # print(out_r[0, ..., 0, 0])
                # print(out_r_1, y_ch)
                assert torch.allclose(out_1, y_ch)


def test_shared_depthwise_conv_no_reshape():
    b = 2
    in_channels = 3
    n_filters = 5
    kernel_size = (2, 2)
    h, w = 5, 5
    layer = SharedDepthwiseConv(
        in_channels=in_channels,
        kernel_size=kernel_size,
        n_filters=n_filters,
        return_reshaped=False,
    )
    x = torch.arange(b * in_channels * h * w).reshape(b, in_channels, h, w).float()
    out = layer(x)

    # Expected output shape: batch × channels × (H−k+1) × (W−k+1)
    assert out.shape == (
        b,
        n_filters * in_channels,
        h - kernel_size[0] + 1,
        w - kernel_size[1] + 1,
    )

    # Check same weights used across channels
    with torch.no_grad():
        # weights = torch.ones_like(layer.shared_weights)
        # layer.shared_weights = torch.nn.Parameter(weights)
        out = layer(x)
        weights = layer.shared_weights.clone()
        assert weights.shape == (n_filters, 1, *kernel_size)
        for filter_ix in range(n_filters):
            # same filter for all chs
            weight = weights[filter_ix : filter_ix + 1]
            for ch_ix in range(in_channels):
                out_ix = ch_ix * n_filters + filter_ix
                y_ch = (
                    F.conv2d(x[:, ch_ix : ch_ix + 1], weight, bias=None)
                    + layer.bias_w[out_ix]
                )[:, 0]

                out_1 = out[:, out_ix]

                # torch.set_printoptions(precision=2)
                # torch.set_printoptions(sci_mode=False)
                # print(out_r[0, ..., 0, 0])
                # print(out_r_1, y_ch)
                assert torch.allclose(out_1, y_ch)
