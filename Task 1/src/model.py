"""Linear regression two ways: the closed-form normal equation (the notebook's LinearRegression class)
and batch gradient descent on the mean squared error (the notebook's training loop)."""
import numpy as np


class LinearRegression:
    """Ordinary least squares with the normal equation, theta = (X_b^T X_b)^-1 X_b^T y."""

    def __init__(self):
        self.coefficients = None
        self.intercept = None
        self.r2score = None

    def fit(self, X, y):
        n = len(X)
        x_b = np.c_[np.ones((n, 1)), X]  # add bias term
        self.coefficients = np.linalg.inv(x_b.T.dot(x_b)).dot(x_b.T).dot(y)
        self.intercept = self.coefficients[0]
        y_pred = x_b.dot(self.coefficients)
        self.r2score = 1 - (np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2))
        self.y_pred = y_pred

    def predict(self, X):
        x_b = np.c_[np.ones((len(X), 1)), X]
        return x_b.dot(self.coefficients)


def mse(X_b, y, theta):
    return float(np.mean((X_b.dot(theta) - y) ** 2))


def r2(X_b, y, theta):
    y_pred = X_b.dot(theta)
    return float(1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2))


def gradient_descent(X_b, y, theta0, learning_rate, n_iterations):
    """The notebook's loop: theta -= lr * 2/m X_b^T (X_b theta - y).

    Returns the final theta and the MSE after every iteration (the notebook does not record it).
    theta0 is copied, so the caller's array is not changed."""
    m = X_b.shape[0]
    theta = np.array(theta0, dtype=float).reshape(-1, 1).copy()
    history = []
    for _ in range(n_iterations):
        gradients = 2/m * X_b.T.dot(X_b.dot(theta) - y)
        theta -= learning_rate * gradients
        history.append(mse(X_b, y, theta))
    return theta, history
