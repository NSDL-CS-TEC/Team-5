"""The notebook's three figures, plus the cost curve of gradient descent (not in the notebook)."""
import os

import matplotlib.pyplot as plt


def _save(fig, fig_dir, name):
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, name), dpi=120, bbox_inches='tight')
    plt.close(fig)


def plot_closed_form(x, y, y_pred, fig_dir):
    fig = plt.figure()
    plt.scatter(x, y, color='blue', label='Data points')
    plt.plot(x, y_pred, color='red', label='Regression line')
    plt.title('Linear Regression')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    _save(fig, fig_dir, 'closed_form_fit.png')


def plot_initial_line(X, y, X_b, theta0, fig_dir):
    fig = plt.figure()
    plt.scatter(X, y, color='blue', label='Data points')
    plt.plot(X, X_b.dot(theta0), color='red', label='Regression line (No Gradient Descent)')
    plt.title('Linear Regression')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    _save(fig, fig_dir, 'initial_line.png')


def plot_gradient_descent(X, y, X_b, theta, fig_dir):
    fig = plt.figure(figsize=(10, 6))
    plt.scatter(X, y, color='blue', label='Data points')
    plt.plot(X, X_b.dot(theta), color='green', label='Regression line (Gradient Descent)')
    plt.title('Linear Regression with Gradient Descent')
    plt.xlabel('Feature')
    plt.ylabel('Target')
    plt.legend()
    _save(fig, fig_dir, 'gradient_descent_fit.png')


def plot_cost(history, mse_ols, learning_rate, fig_dir):
    fig = plt.figure()
    plt.plot(range(1, len(history) + 1), history, label='gradient descent')
    plt.axhline(mse_ols, color='black', ls='--', lw=1, label='closed form (minimum)')
    plt.yscale('log')
    plt.xlabel('iteration')
    plt.ylabel('mean squared error')
    plt.title(f'Gradient descent cost (learning rate = {learning_rate})')
    plt.legend()
    _save(fig, fig_dir, 'gradient_descent_cost.png')
