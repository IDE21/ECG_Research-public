"""The two pre-specified network architectures. Input is batch x 12 leads x 2800 samples; output is one logit per record."""
import torch
from torch import nn

KERNEL = 17
DROPOUT = 0.2
DOWNSAMPLE = 4
RESNET_FILTERS = (64, 128, 196, 256, 320)
BIGRU_FILTERS = (64, 128, 196)
GRU_HIDDEN = 128
GRU_LAYERS = 2


def conv(in_channels, out_channels, stride=1):
    return nn.Conv1d(in_channels, out_channels, KERNEL, stride=stride, padding=KERNEL // 2, bias=False)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.path = nn.Sequential(conv(in_channels, out_channels), nn.BatchNorm1d(out_channels), nn.ReLU(), nn.Dropout(DROPOUT),
                                  conv(out_channels, out_channels, stride))
        self.skip = nn.Sequential(nn.MaxPool1d(stride, ceil_mode=True), nn.Conv1d(in_channels, out_channels, 1, bias=False))
        self.finish = nn.Sequential(nn.BatchNorm1d(out_channels), nn.ReLU(), nn.Dropout(DROPOUT))

    def forward(self, x):
        return self.finish(self.path(x) + self.skip(x))


def stem():
    return nn.Sequential(conv(12, RESNET_FILTERS[0]), nn.BatchNorm1d(RESNET_FILTERS[0]), nn.ReLU())


def blocks(filters):
    return nn.Sequential(*[ResidualBlock(a, b, DOWNSAMPLE) for a, b in zip(filters, filters[1:])])


class ResNet1d(nn.Module):
    """Primary model. Four residual blocks reduce 2800 samples to 11 steps, which are flattened into one linear output."""

    def __init__(self):
        super().__init__()
        self.stem, self.blocks = stem(), blocks(RESNET_FILTERS)
        self.head = nn.Linear(11 * RESNET_FILTERS[-1], 1)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).flatten(1)).squeeze(1)


class CnnBiGru(nn.Module):
    """Sensitivity model. Two residual blocks reduce 2800 samples to 175 steps, read in both directions by a recurrent network."""

    def __init__(self):
        super().__init__()
        self.stem, self.blocks = stem(), blocks(BIGRU_FILTERS)
        self.gru = nn.GRU(BIGRU_FILTERS[-1], GRU_HIDDEN, GRU_LAYERS, batch_first=True, bidirectional=True, dropout=DROPOUT)
        self.head = nn.Linear(2 * GRU_HIDDEN, 1)

    def forward(self, x):
        sequence, _ = self.gru(self.blocks(self.stem(x)).transpose(1, 2))
        return self.head(sequence.mean(dim=1)).squeeze(1)


ARCHITECTURES = {"resnet": ResNet1d, "cnn_bigru": CnnBiGru}
