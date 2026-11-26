"""Shallow fully connected network and the evaluation helper (Section 3 of the notebook)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

criterion = nn.BCELoss()


class ShallowFCN(nn.Module):
    """Shallow fully connected network: one hidden layer + sigmoid output."""
    def __init__(self, n_inputs=144, n_hidden=32):
        super(ShallowFCN, self).__init__()
        self.fc1 = nn.Linear(n_inputs, n_hidden)
        self.fc2 = nn.Linear(n_hidden, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x


def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate(model, X, Y, params=("acc",)):
    """Same metrics as in Assignment 4; 'loss' is the mean binary cross-entropy."""
    device = next(model.parameters()).device
    results = []
    model.eval()
    with torch.no_grad():
        inputs = torch.from_numpy(X).to(device)
        predicted_t = model(inputs)
        labels_t = torch.from_numpy(np.asarray(Y, dtype='float32')).reshape(-1, 1).to(device)
        loss = criterion(predicted_t, labels_t).item()
    model.train()
    predicted = predicted_t.cpu().numpy()

    for param in params:
        if param == 'loss':
            results.append(loss)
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
