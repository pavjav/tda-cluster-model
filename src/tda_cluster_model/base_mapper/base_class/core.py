"""
Mapper classes for topological data analysis.

This module contains base and specialized mapper classes for constructing
Mapper graphs from data.
"""

from numpy import max, log, exp, clip, diag, ones, ceil, where, min, ndarray


class BaseCompute:
    """
    Base class for Mapper construction.

    This class provides the foundation for building Mapper graphs from data
    using various clustering and covering techniques.
    """

    @staticmethod
    def sigmoid(z):
        """Compute sigmoid function with numerical stability."""
        # Clip z to prevent overflow
        z = clip(z, -250, 250)
        return 1.0 / (1.0 + exp(-z))

    @staticmethod
    def inverse_sigmoid(z):
        """Compute inverse sigmoid function."""
        # Avoid log(0) by clipping
        z = clip(z, 1e-15, 1 - 1e-15)
        return log(z / (1 - z))


class BaseClass(BaseCompute):
    """
    Base class for Mapper construction.

    This class provides the foundation for building Mapper graphs from data
    using various clustering and covering techniques.
    """

    def __init__(self, n_intervals=None, delta=None):
        """
        Initialize the BaseMapper.

        Parameters
        ----------
        cover : str, default="cubical"
            Type of covering method to use ("cubical" or "cubical")
        cluster : str, default="DBSCAN"
            Clustering algorithm to use ("DBSCAN" or "HDBSCAN")
        type : str, default="regressor"
            Problem type ("regressor" or "binary_logistic")
        n_intervals : int, optional
            Number of intervals for the covering
        gain : float, default=0.3
            Overlap fraction for the covering
        min_cluster_size : int, default=5
            Minimum cluster size for DBSCAN/HDBSCAN
        min_samples : int, optional
            Minimum samples for HDBSCAN
        delta : float, optional
            Epsilon parameter for clustering
        threshold : float, default=0.5
            Decision threshold for binary classification
        """
        self.n_intervals = n_intervals
        self.delta = delta

    def _compute_optimal_parameters(self, X_unique, y_unique, eps_buffer=1e-7):
        """Compute optimal parameters for the mapper construction."""

        if self.delta is not None and self.n_intervals is not None:
            return self.delta, self.n_intervals
        else:
            from sklearn.metrics import pairwise_distances
            if hasattr(self, "X_unique_dist_matrix"):
                dist_matrix = self.X_unique_dist_matrix
            else:
                # Compute pairwise distance matrix
                dist_matrix = pairwise_distances(X_unique)
            min_dist = min(
                dist_matrix + dist_matrix.max() * diag(ones(X_unique.shape[0]))
            )
            max_dist = max(dist_matrix)
            b = log(X_unique.shape[0]) / log(max_dist / min_dist)
            a = (1 / X_unique.shape[0]) * (min_dist ** (-b))
            d = 8 * (2 * log(X_unique.shape[0]) / (a * X_unique.shape[0])) ** (1 / b)
            y_dist = pairwise_distances(y_unique.reshape(-1, 1))
            V = max(y_dist[where(dist_matrix <= d)])
            V_plus = V + eps_buffer
            r = int(ceil(V_plus / self.gain))

        if self.n_intervals is None:
            self.n_intervals = r
        else:
            self.n_intervals = self.n_intervals

        if self.delta is None:
            self.delta = d
        else:
            self.delta = self.delta

        return self.delta, self.n_intervals
