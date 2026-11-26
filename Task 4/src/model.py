"""EEGNet (PyTorch implementation by S. Ravindran, github.com/aliasvishnu/EEGNet, MIT License) with
the four changes described in Section 2 of the notebook, plus the evaluation helpers.

Behaviour kept on purpose, to reproduce the original:
- `F.dropout(x, rate)` is called without `training=...`, so dropout is also active when evaluating.
  `evaluate_without_dropout` switches it off (Section 6).
- The model is never put in `eval()` mode, so BatchNorm normalizes with the statistics of the set
  being evaluated (the whole set is passed as one batch).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score


class EEGNet(nn.Module):
    def __init__(self, n_channels=8, n_times=1025, dropout=0.25):
        super(EEGNet, self).__init__()
        self.T = n_times
        self.dropout = dropout   # dropout rate (0.25 in the original; 0 = no dropout)

        # Layer 1
        self.conv1 = nn.Conv2d(1, 16, (1, n_channels), padding=0)
        self.batchnorm1 = nn.BatchNorm2d(16, affine=False)

        # Layer 2
        self.padding1 = nn.ZeroPad2d((16, 17, 0, 1))
        self.conv2 = nn.Conv2d(1, 4, (2, 32))
        self.batchnorm2 = nn.BatchNorm2d(4, affine=False)
        self.pooling2 = nn.MaxPool2d(2, 4)

        # Layer 3
        self.padding2 = nn.ZeroPad2d((2, 1, 4, 3))
        self.conv3 = nn.Conv2d(4, 4, (8, 4))
        self.batchnorm3 = nn.BatchNorm2d(4, affine=False)
        self.pooling3 = nn.MaxPool2d((2, 4))

        # FC Layer: its size depends on the number of time samples.
        # The original fixed it to 4*2*7 for T = 120; here it is computed.
        self.fc_in = self._flat_size(n_channels, n_times)
        self.fc1 = nn.Linear(self.fc_in, 1)
        # The size computation passed zeros through the BatchNorm layers,
        # so their running statistics are reset.
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats()

    def _features(self, x):
        # Layer 1
        x = F.elu(self.conv1(x))
        x = self.batchnorm1(x)
        x = F.dropout(x, self.dropout)
        x = x.permute(0, 3, 1, 2)

        # Layer 2
        x = self.padding1(x)
        x = F.elu(self.conv2(x))
        x = self.batchnorm2(x)
        x = F.dropout(x, self.dropout)
        x = self.pooling2(x)

        # Layer 3
        x = self.padding2(x)
        x = F.elu(self.conv3(x))
        x = self.batchnorm3(x)
        x = F.dropout(x, self.dropout)
        x = self.pooling3(x)
        return x

    def _flat_size(self, n_channels, n_times):
        with torch.no_grad():
            out = self._features(torch.zeros(2, 1, n_times, n_channels))
        return out[0].numel()

    def forward(self, x):
        x = self._features(x)

        # FC Layer
        x = x.reshape(-1, self.fc_in)
        x = torch.sigmoid(self.fc1(x))
        return x


def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate(model, X, Y, params=("acc",)):
    """Metrics of the original implementation. Dropout stays active if the model has a rate > 0."""
    device = next(model.parameters()).device
    results = []

    with torch.no_grad():
        inputs = torch.from_numpy(X).to(device)
        predicted = model(inputs)
    predicted = predicted.cpu().numpy()

    for param in params:
        if param == 'acc':
            results.append(accuracy_score(Y, np.round(predicted)))
        if param == "auc":
            results.append(roc_auc_score(Y, predicted))
        if param == "recall":
            results.append(recall_score(Y, np.round(predicted)))
        if param == "precision":
            results.append(precision_score(Y, np.round(predicted)))
        if param == "fmeasure":
            precision = precision_score(Y, np.round(predicted))
            recall = recall_score(Y, np.round(predicted))
            # the original divides without a guard and raises ZeroDivisionError when nothing is predicted
            # as Movement; F1 is 0 in that case (the reported run never reached it)
            results.append(2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0)
    return results


def evaluate_without_dropout(model, X, Y, params=("acc",)):
    """Dropout is only used during training: it is switched off to evaluate, then restored."""
    rate = model.dropout
    model.dropout = 0.0
    results = evaluate(model, X, Y, params)
    model.dropout = rate
    return results
