"""L2 (Ridge) and L1 (Lasso) penalties (Sections 4 and 5 of the notebook).

Only the weight tensors are regularized (the three convolution kernels and the FC layer); biases are
not, and the BatchNorm layers have no trainable parameters (affine=False). `m` is the number of
training examples, as in formula (2) of the course Regularization notebook.
"""
import torch


def get_weight_matrices(model):
    """Weight tensors W[l] of each layer (conv kernels + FC). Biases are not regularized."""
    return [model.conv1.weight, model.conv2.weight, model.conv3.weight, model.fc1.weight]


def compute_cost_with_regularization(criterion, outputs, labels, model, lambd, m):
    """J = cross-entropy + (lambda / 2m) * sum_l sum_k sum_j (W[l]_kj)^2   (L2)"""
    cross_entropy_cost = criterion(outputs, labels)

    L2_regularization_cost = 0
    for W in get_weight_matrices(model):
        L2_regularization_cost = L2_regularization_cost + torch.sum(torch.square(W))
    L2_regularization_cost = (lambd / (2 * m)) * L2_regularization_cost

    cost = cross_entropy_cost + L2_regularization_cost
    return cost, cross_entropy_cost


def compute_cost_with_l1_regularization(criterion, outputs, labels, model, lambd, m):
    """J = cross-entropy + (lambda / m) * sum_l sum_k sum_j |W[l]_kj|   (L1)"""
    cross_entropy_cost = criterion(outputs, labels)

    L1_regularization_cost = 0
    for W in get_weight_matrices(model):
        L1_regularization_cost = L1_regularization_cost + torch.sum(torch.abs(W))
    L1_regularization_cost = (lambd / m) * L1_regularization_cost

    cost = cross_entropy_cost + L1_regularization_cost
    return cost, cross_entropy_cost


def sum_squared_weights(model):
    """sum of W^2 over all weight matrices: how large the weights are after training."""
    with torch.no_grad():
        return sum(torch.sum(W ** 2).item() for W in get_weight_matrices(model))


def all_weights(model):
    with torch.no_grad():
        return torch.cat([W.flatten() for W in get_weight_matrices(model)]).cpu().numpy()


def weight_sparsity(model, thr=1e-3):
    """Percentage of weights with |w| < thr (weights that L1 has driven to ~0)."""
    with torch.no_grad():
        W_all = torch.cat([W.flatten() for W in get_weight_matrices(model)])
        return 100.0 * (W_all.abs() < thr).float().mean().item()
