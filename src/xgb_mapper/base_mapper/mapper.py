"""
Mapper classes for topological data analysis.

This module contains base and specialized mapper classes for constructing
Mapper graphs from data.
"""

from numpy import mean, log, unique, array, argmin, sum, ndarray
from sklearn.utils import check_array
from .cube_cover import ExclusiveCubicalCover
from .base_class import BaseClass

from gtda.mapper import (
    make_mapper_pipeline,
    plot_static_mapper_graph,
)

import typing

class BaseMapper(BaseClass):
    """
    Base class for Mapper construction.

    This class provides the foundation for building Mapper graphs from data
    using various clustering and covering techniques.
    """

    def __init__(
        self,
        cover: str|None="cubical",
        cluster: str|None="DBSCAN",
        type: str|None="regressor",
        n_intervals: int|None=None,
        gain: float|None=0.3,
        min_cluster_size: int|None=2,
        min_samples: int|None=2,
        delta: float|None=None,
        threshold: float|None=0.5,
        smoothing: bool=True,
    ):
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
        smoothing : bool, default=True
            Whether to apply local smoothing to representative node values
        """
        if cover is None:
            cover = "cubical"
        elif cover not in ["cubical"]:
            raise Exception("cover must be one of ['cubical']")
        else:
            self.cover = cover
        
        if cluster is None:
            cluster = "DBSCAN"
        elif cluster not in ["DBSCAN", "HDBSCAN"]:
            raise Exception("cluster must be one of ['DBSCAN', 'HDBSCAN']")
        else:
            self.cluster = cluster
        
        if type is None:
            type = "regressor"
        elif type not in ["regressor", "binary:logistic"]:
            raise Exception("type must be one of ['regressor', 'binary:logistic']")
        else:
            self.type = type

        if isinstance(gain, (float, int)):
            if 0.0 <= gain < 1.0:
                self.gain = gain
            else:
                raise Exception("gain must be a float in [0.0, 1.0)")
        elif gain is None:
            self.gain = 0.3
        else:
            raise Exception("gain must be a float in [0.0, 1.0)")
        if isinstance(min_cluster_size, int):
            if min_cluster_size > 0:
                self.min_cluster_size = min_cluster_size
            else:
                raise Exception("min_cluster_size must be a positive integer")
        elif min_cluster_size is None:
            self.min_cluster_size = 2
        else:
            raise Exception("min_cluster_size must be a positive integer")
        if isinstance(min_samples, int):
            if min_samples > 0:
                self.min_samples = min_samples
            else:
                raise Exception("min_samples must be a positive integer")
        elif min_samples is None and type=='HDBSCAN':
            self.min_samples = self.min_cluster_size
        elif min_samples is None:
            self.min_samples = 2
        else:
            raise Exception("min_samples must be a positive integer")
        if isinstance(threshold, (float, int)):
            if 0.0 <= threshold <= 1.0:
                self.threshold = threshold
            else:
                raise Exception("threshold must be a float in [0.0, 1.0]")
        elif threshold is None:
            self.threshold = 0.5
        else:
            raise Exception("threshold must be a float in [0.0, 1.0]")
        self.smoothing = smoothing
        super().__init__(n_intervals=n_intervals, delta=delta)
        self._fitted = False

    def __sklearn_is_fitted__(self):
        """Check if the estimator has been fitted."""
        return hasattr(self, "_fitted") and self._fitted

    def get_params(self):
        """Get parameters for this estimator."""
        return {
            "cover": self.cover,
            "cluster": self.cluster,
            "type": self.type,
            "n_intervals": self.n_intervals,
            "gain": self.gain,
            "min_cluster_size": self.min_cluster_size,
            "min_samples": self.min_samples,
            "delta": self.delta,
            "threshold": self.threshold,
            "smoothing": self.smoothing,
        }

    def set_params(self, **params):
        """Set the parameters of this estimator."""
        for param, value in params.items():
            setattr(self, param, value)
        return self

    def _setup_covering(self):
        """Setup the covering structure."""
        return ExclusiveCubicalCover(
            n_intervals=self.n_intervals, overlap_frac=self.gain
        )

    def _setup_clustering(self):
        """Setup the clustering algorithm."""
        if self.cluster == "DBSCAN":
            from sklearn.cluster import DBSCAN

            return DBSCAN(
                eps=self.delta,
                min_samples=self.min_samples
            )
        elif self.cluster == "HDBSCAN":
            from sklearn.cluster import HDBSCAN

            return HDBSCAN(
                min_cluster_size=self.min_cluster_size,
                min_samples=self.min_samples,
                cluster_selection_epsilon=self.delta,
            )

    def fit(
        self,
        X: ndarray,
        y: ndarray,
        eps_buffer: float=1e-7,
    ):
        """Fit the Mapper model to the data."""

        X = check_array(X, ensure_min_samples=2, ensure_2d=True)
        y = check_array(y, ensure_2d=False, ensure_min_samples=2)

        if hasattr(self, "X_unique_ind"):
            self.y_unique = y[self.X_unique_ind]
            self.X_unique = X[self.X_unique_ind]
        else:
            unique_indices = unique(X, axis=0, return_index=True)[1]
            self.X_unique = X[unique_indices]
            self.y_unique = y[unique_indices]                

        self.n_features_in_ = X.shape[1]

        self._compute_optimal_parameters(
            X_unique=self.X_unique,
            y_unique=self.y_unique,
            eps_buffer=eps_buffer
        )

        cover = self._setup_covering()
        clusterer = self._setup_clustering()

        # Create mapping function based on problem type
        if self.type == "regressor":
            self._mapping_func = lambda x: x  # Identity for regression
        elif self.type == "binary:logistic":
            # For binary logistic, we map the labels to logit values
            self._mapping_func = self.inverse_sigmoid

        # Fit the pipeline (this is where most of the computation happens)
        self._pipe = make_mapper_pipeline(
            filter_func=self._mapping_func,
            cover=cover,
            clusterer=clusterer,
            verbose=False,
            n_jobs=1,  # Reduced for memory efficiency
        )
        # Transform data
        self._graph = self._pipe.fit_transform(X)

        # Extract node information
        self._node_elements = self._graph.vs["node_elements"]
        self._node_centroids = []
        self._node_values = []
        if self.smoothing:
            self._node_sizes = [len(elements) for elements in self._node_elements if len(elements) > 0]
        # Compute centroids and representative values for each node
        for i, elements in enumerate(self._node_elements):
            if len(elements) > 0:
                centroid = mean(X[elements], axis=0)
                self._node_centroids.append(centroid)

                # For regression: mean of y values
                # For classification: mean of mapped values
                node_y_values = y[elements]
                representative_value = mean(node_y_values)

                self._node_values.append(representative_value)

        if self.smoothing:
            temp = []
            adj_matrix = array(self._graph.get_adjacency())
            for i, value in enumerate(self._node_values):
                neighbor_indices = array(adj_matrix[i].nonzero()[0])
                if len(neighbor_indices) > 0:
                    total_size = self._node_sizes[i] + sum([self._node_sizes[j] for j in neighbor_indices])
                    values = [(self._node_values[j]*self._node_sizes[j]) for j in neighbor_indices]
                    values.append(value*self._node_sizes[i])
                    neighbor_values = array(values)
                    smoothed_value = sum(neighbor_values)/total_size
                    temp.append(smoothed_value)
                else:
                    temp.append(value)
            self._node_values = temp

        self._fitted = True

        return self

    def predict(self, X: ndarray):
        """
        Predict using the mapper.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict

        Returns
        -------
        y_pred : array of shape (n_samples,)
            Predictions for each sample
        """
        if not self.__sklearn_is_fitted__():
            raise Exception("This mapper has not been fitted yet.")

        X = check_array(X, ensure_2d=True)
        predictions = []

        # Pre-compute centroids for faster lookup
        centroids = array(self._node_centroids)

        for sample in X:
            # Find closest node centroid
            distances = sum((centroids - sample) ** 2, axis=1)
            closest_node_idx = argmin(distances)

            # Return the representative value for that node
            pred_value = self._node_values[closest_node_idx]

            if self.type == "binary:logistic":
                pred_value = int(self.sigmoid(pred_value) > self.threshold)

            predictions.append(pred_value)

        return array(predictions)

    def predict_logits(self, X: ndarray):
        """
        Predict using the mapper.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict

        Returns
        -------
        y_pred : array of shape (n_samples,)
            Predictions for each sample
        """
        if not self.__sklearn_is_fitted__():
            raise Exception("This mapper has not been fitted yet.")

        if self.type != "binary:logistic":
            raise Exception("Logit prediction is for logistic models only.")

        X = check_array(X, ensure_2d=True)
        logits = []

        # Pre-compute centroids for faster lookup
        centroids = array(self._node_centroids)

        for sample in X:
            # Find closest node centroid
            distances = sum((centroids - sample) ** 2, axis=1)
            closest_node_idx = argmin(distances)

            # Return the representative value for that node
            pred_value = self._node_values[closest_node_idx]

            logits.append(pred_value)

        return array(logits)

    def predict_proba(self, X: ndarray):
        """
        Predict class probabilities for binary logistic regression.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict

        Returns
        -------
        y_proba : array of shape (n_samples, 2)
            Probability estimates for each class
        """
        if self.type != "binary:logistic":
            raise Exception(
                "Probability prediction is only supported for binary logistic regression."
            )

        logits = self.predict_logits(X)
        probabilities = []

        for logit in logits:
            prob = self.sigmoid(logit)
            probabilities.append([1 - prob, prob])

        return array(probabilities)

    def score(self, X: ndarray, y: ndarray):
        """
        Return the coefficient of determination R^2 of the prediction if type is regressor,
        or accuracy if type is binary:logistic.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples
        y : array-like of shape (n_samples,)
            True values

        Returns
        -------
        score : float
            R^2 score
        """
        if not self.__sklearn_is_fitted__():
            raise Exception("This mapper has not been fitted yet.")

        y_pred = self.predict(X)

        if self.type == "regressor":
            ss_res = sum((y - y_pred) ** 2)
            ss_tot = sum((y - mean(y)) ** 2)
            return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        elif self.type == "binary:logistic":
            # Accuracy for binary classification
            return mean(y_pred == y)

    def loss(self, X: ndarray, y: ndarray, eps: float=1e-7):
        if not self.__sklearn_is_fitted__():
            raise Exception("This mapper has not been fitted yet.")
        yhat = self.predict(X)
        if self.type == "regressor":
            return mean((yhat - y) ** 2)
        elif self.type == "binary:logistic":
            return -mean(y * log(yhat + eps) + (1.0 - y) * log(1.0 - yhat + eps))
