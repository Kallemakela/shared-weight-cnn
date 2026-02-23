# %%
"""
Runs a shared CNN on the motor tapping dataset.
"""
#!%load_ext autoreload
#!%autoreload 2

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import mne_nirs
import pytorch_lightning as pl
from sklearn.model_selection import cross_val_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pytorch_lightning.callbacks import ModelCheckpoint
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from skorch import NeuralNetClassifier
from skorch.callbacks import Callback, LRScheduler, Checkpoint, EpochScoring
from skorch.dataset import ValidSplit
from SKUtils.StandardScalerND import StandardScalerND
from sklearn.metrics import accuracy_score
from skorch.dataset import Dataset

from fastfnirs.deep_learning import DCN, EEGNet
from fastfnirs.classification import NestedCV, get_cv_from_str
from fastfnirs.dataset import BrainDataset
from shared_cnn.shared import SharedDepthwiseConv
from fastfnirs.bids_to_mne import bids_to_mne
from fastfnirs.utils import get_subjects
from fastfnirs.deep_learning.utils import to_torch_dataset, ValScoring
from fastfnirs.deep_learning.skorch import NestedCVSkorch

# %%

datapath = mne_nirs.datasets.fnirs_motor_group.data_path()
root_path = datapath

# %%

subjects = get_subjects(root_path)
process_raw_kwargs = dict(
    h_freq=0.1,
    l_freq=0.01,
    sci_threshold=0.5,
    verbose=False,
)
epochs_kwargs = dict(
    tmin=-5,
    tmax=12,
)
epochs_dict = bids_to_mne(
    root_path,
    process_raw_kwargs=process_raw_kwargs,
    epochs_kwargs=epochs_kwargs,
)
epochs_dict = epochs_dict["tapping"]
# %%

bd = BrainDataset(epochs_dict).load_epoch_data()

event_mapping = {
    "Tapping/Left": 0,
    "Tapping/Right": 1,
    # 'Control': 2,
}
bd.event_name_mapping_task = event_mapping
bd.get_full_dataset()
bd.apply_ch_selection(ch_selection="hbo")
bd.keep_classes(list(event_mapping.values()))
bd.downsample(60)
# X_all = bd.Xc.astype(np.float32)
# y_all = bd.yc.astype(np.int64)
X_all = bd.Xc.astype(np.float32)
y_all = bd.yc.astype(np.int64)
print(X_all.shape, np.unique(y_all, return_counts=True))

# %%


class PermuteLayer(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return x.permute(*self.dims)


class PrintShapeLayer(nn.Module):
    def __init__(self, name=""):
        super().__init__()
        self.name = name

    def forward(self, x):
        # print(self.name, x.shape)
        return x


class SharedCNN(nn.Module):
    def __init__(self, n_chs, num_timesteps, num_classes, p_dropout=0.5):
        super().__init__()
        self.n_chs = n_chs
        self.num_timesteps = num_timesteps
        self.num_classes = num_classes
        n_filters = 2

        self.block1 = nn.Sequential(
            SharedDepthwiseConv(
                n_chs, (1, num_timesteps // 4), n_filters=n_filters, bias=False
            ),
            nn.Flatten(2, 3),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            PrintShapeLayer("block1"),
        )  # (b, c, n_filters, t//4 + ceil(t/8))
        self.block2 = nn.Sequential(
            SharedDepthwiseConv(
                n_chs,
                (1, num_timesteps // 4),
                n_filters=n_filters,
                bias=False,
            ),
            nn.Flatten(2, 3),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Dropout(p=p_dropout),
            PrintShapeLayer("block2"),
        )  # (b, c, n_filters, ~t//16)
        b3_in_channels = n_chs
        self.block3 = nn.Sequential(
            nn.Conv2d(
                b3_in_channels,
                b3_in_channels,
                (4, 4),
                groups=b3_in_channels,
                bias=False,
            ),  # (b, c, 1, 1)
            PrintShapeLayer("block3c1"),
            nn.Conv2d(
                b3_in_channels,
                16,
                1,
                bias=False,
            ),  # (b, 16, 1, 1)
            PrintShapeLayer("block3c2"),
            nn.ReLU(),
            nn.Dropout(p=p_dropout),
        )
        self.classifier = nn.Linear(16, num_classes)

    def forward(self, x):
        batch_size = x.shape[0]
        if x.shape == (batch_size, self.n_chs, self.num_timesteps):
            x = x.unsqueeze(2)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# sub = "sub-04"
# batch = (
#     torch.from_numpy(bd.X[sub].astype(np.float32)).unsqueeze(2)[:32],
#     torch.from_numpy(bd.y[sub].astype(np.int64))[:32],
# )
# print(batch[0].shape, batch[1].shape)
# in_chs = batch[0].shape[1]
# T = batch[0].shape[3]
# print(f"in_chs: {in_chs}, T: {T}")
# net = SharedCNN(in_chs, T, 2)
# out = net(batch[0])

# param_count = sum(p.numel() for p in net.parameters() if p.requires_grad)
# print(f"param_count: {param_count}")
# for pname, p in net.named_parameters():
#     n_params = p.numel()
#     print(f"{pname}: {n_params}")

# out.shape
# %%

eegnet_params = {
    "n_chs": bd.Xc.shape[1],
    "num_timesteps": bd.Xc.shape[2],
    "num_classes": 2,
    "kernel_size_1": 12,
    "stride_1": 2,
    "F1": 4,
    "D": 2,
    "F2_mult": 2,
    "p_dropout": 0.5,
    "lr": 1e-3,
}
shared_cnn_params = {
    "n_chs": bd.Xc.shape[1],
    "num_timesteps": bd.Xc.shape[2],
    "num_classes": 2,
    "p_dropout": 0.5,
}
net_params = shared_cnn_params
base_model = SharedCNN
# net_params = eegnet_params
# base_model = EEGNet
net_params = {f"module__{k}": v for k, v in net_params.items()}

sub_scores = []
outer_cv_str = "sk5_r1"  # stratified 5-fold cross-validation (1 repeat)
inner_cv_str = None  # no hyperparam tuning
# for subject in subjects:
#     Xs, ys = bd.X[subject].astype(np.float32), bd.y[subject].astype(np.int64)

# cross val score for all epochs
cv = NestedCVSkorch(
    outer_cv=outer_cv_str,
    inner_cv=inner_cv_str,
    net_params=net_params,
    base_model=base_model,
    max_epochs=500,
    scoring=accuracy_score,
    get_model_kwargs={
        "criterion": nn.CrossEntropyLoss,
        "batch_size": 32,
    },
)
cv.fit(X_all, y_all)
sub_scores.append(cv.test_scores)


# plt.plot(np.array(sub_scores).mean(axis=1).T)
for sub_i in range(len(sub_scores)):
    plt.plot(sub_scores[sub_i].mean(axis=0), label=f"{subjects[sub_i]}")
plt.legend()
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

# %%
