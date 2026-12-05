import numpy as np


class LinearRegressionScratch:
    """Linear regression trained with batch gradient descent using NumPy only."""

    def __init__(self, learning_rate=0.05, n_iterations=5000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.theta = None
        self.cost_history = []

    @staticmethod
    def hypothesis(X, theta):
        """Compute predictions: h(X) = X @ theta."""
        return X @ theta

    @staticmethod
    def compute_cost(X, y, theta):
        """Mean squared error cost: (1/m) * sum((X theta - y)^2)."""
        m = len(y)
        errors = X @ theta - y
        return float((errors @ errors) / m)

    @staticmethod
    def compute_gradient(X, y, theta):
        """Gradient of MSE with respect to theta: (2/m) X.T @ (X theta - y)."""
        m = len(y)
        errors = X @ theta - y
        return (2 / m) * (X.T @ errors)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of rows.")

        # First column is the intercept/bias feature.
        X_with_bias = np.c_[np.ones((X.shape[0], 1)), X]
        self.theta = np.zeros(X_with_bias.shape[1], dtype=float)
        self.cost_history = []

        for _ in range(self.n_iterations):
            gradient = self.compute_gradient(X_with_bias, y, self.theta)
            self.theta -= self.learning_rate * gradient
            self.cost_history.append(
                self.compute_cost(X_with_bias, y, self.theta)
            )
        return self

    def predict(self, X):
        if self.theta is None:
            raise RuntimeError("Call fit() before predict().")
        X = np.asarray(X, dtype=float)
        X_with_bias = np.c_[np.ones((X.shape[0], 1)), X]
        return self.hypothesis(X_with_bias, self.theta)
