"""Logistic regression as a one-neuron network: the graded functions of the notebook (parts 4 and 5)."""
import numpy as np


def sigmoid(z):
    """Compute the sigmoid of z (scalar or numpy array of any size)."""
    s = 1 / (1 + np.exp(-z))
    return s


def initialize_with_zeros(dim):
    """w: zeros of shape (dim, 1); b: 0."""
    w = np.zeros((dim, 1))
    b = 0

    assert(w.shape == (dim, 1))
    assert(isinstance(b, float) or isinstance(b, int))
    return w, b


def propagate(w, b, X, Y):
    """Cost (negative log-likelihood) and its gradient.

    w: (n_x, 1), b: scalar, X: (n_x, m), Y: (1, m). Returns {'dw', 'db'}, cost."""
    m = X.shape[1]

    # forward propagation (from X to cost)
    A = sigmoid(np.dot(w.T, X) + b)  # compute activation
    cost = -np.sum(Y * np.log(A) + (1 - Y) * np.log(1 - A)) / m    # compute cost

    # backward propagation (to find grad)
    dw = np.dot(X, (A - Y).T) / m
    db = np.sum(A - Y) / m

    assert(dw.shape == w.shape)
    assert(db.dtype == float)
    cost = np.squeeze(cost)
    assert(cost.shape == ())

    grads = {'dw': dw,
             'db': db}
    return grads, cost


def optimize(w, b, X, Y, num_iterations, learning_rate, print_cost=False):
    """Gradient descent; the cost is recorded (and optionally printed) every 100 iterations."""
    costs = []

    for i in range(num_iterations):
        grads, cost = propagate(w, b, X, Y)
        dw = grads['dw']
        db = grads['db']

        w = w - learning_rate * dw
        b = b - learning_rate * db

        if i % 100 == 0:
            costs.append(cost)
        if print_cost and i % 100 == 0:
            print('Cost after iteration %i: %f' % (i, cost))

    params = {'w': w,
              'b': b}
    grads = {'dw': dw,
             'db': db}
    return params, grads, costs


def predict(w, b, X):
    """0/1 predictions (1 when sigmoid(w^T x + b) > 0.5), shape (1, m)."""
    m = X.shape[1]
    Y_prediction = np.zeros((1, m))
    w = w.reshape(X.shape[0], 1)

    A = sigmoid(np.dot(w.T, X) + b)

    for i in range(A.shape[1]):
        Y_prediction[0, i] = 1 if A[0, i] > 0.5 else 0

    assert(Y_prediction.shape == (1, m))
    return Y_prediction


def model(X_train, Y_train, X_test, Y_test, num_iterations=2000, learning_rate=0.5, print_cost=False):
    """Zero initialization + gradient descent + predictions; prints the train and test accuracy."""
    w, b = initialize_with_zeros(X_train.shape[0])
    parameters, grads, costs = optimize(w, b, X_train, Y_train, num_iterations, learning_rate, print_cost)

    w = parameters['w']
    b = parameters['b']

    Y_prediction_test = predict(w, b, X_test)
    Y_prediction_train = predict(w, b, X_train)

    print('train accuracy: {} %'.format(100 - np.mean(np.abs(Y_prediction_train - Y_train)) * 100))
    print('test accuracy: {} %'.format(100 - np.mean(np.abs(Y_prediction_test - Y_test)) * 100))

    d = {'costs': costs,
         'Y_prediction_test': Y_prediction_test,
         'Y_prediction_train': Y_prediction_train,
         'w': w,
         'b': b,
         'learning_rate': learning_rate,
         'num_iterations': num_iterations}
    return d
