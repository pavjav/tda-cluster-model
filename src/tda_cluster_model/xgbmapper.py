"""
Machine learning model implementations for TDA clustering.

This module contains specific implementations of machine learning models
that utilize topological data analysis approaches.
"""

# This file can be used to define specific model classes
# that might use the mapper classes defined in mapper_classes.py

from .base_mapper import BaseMapper
from .base_mapper.base_class import BaseClass

from sklearn.utils import check_array

from numpy import zeros, sum, mean, vectorize, unique, log, array, ones
from sklearn.metrics import pairwise_distances


class XGBMapper(BaseClass):
    def __init__(
        self,
        n_learners=10,
        regularization=None,  # l1,l2,both,None
        learning_rate=0.1,
        mu=0.1,  # l1 coefficient
        eta=0.1,  # l2 coefficient
        cover="cubical",
        cluster="DBSCAN",  # DBSCAN,HDBSCAN
        type="regressor",
        n_intervals=None,
        gain=0.3,
        min_cluster_size=5,
        min_samples=1,
        delta=None,
        init_learner="mean",
        adaptive_intervals=True,
        threshold=0.5,
    ):
        if cover is None:
            self.cover = "cubical"
        elif cover not in ["cubical"]:
            raise Exception("cover must be one of ['cubical']")
        else:
            self.cover = cover
        
        if cluster is None:
            self.cluster = "DBSCAN"
        elif cluster not in ["DBSCAN", "HDBSCAN"]:
            raise Exception("cluster must be one of ['DBSCAN', 'HDBSCAN']")
        else:
            self.cluster = cluster
        
        if type is None:
            self.type = "regressor"
        elif type not in ["regressor", "binary:logistic"]:
            raise Exception("type must be one of ['regressor', 'binary:logistic']")
        else:
            self.type = type

        if n_learners is None:
            self.n_learners = 10
        elif isinstance(n_learners, int):
            if n_learners >= 1:
                self.n_learners = n_learners
            else:
                raise Exception("n_learners must be a positive integer")
        else:
            raise Exception("n_learners must be a positive integer")

        if regularization is None:
            self.regularization = None
        elif regularization not in ["l1", "l2"]:
            raise Exception("regularization must be one of ['l1', 'l2']")
        else:
            self.regularization = regularization

        if learning_rate is None:
            self.learning_rate = 0.1
        elif isinstance(learning_rate, (float, int)):
            if 0.0 < learning_rate:
                self.learning_rate = learning_rate
            else:
                raise Exception("learning_rate must be a positive float")
        else:
            raise Exception("learning_rate must be a positive float")

        if mu is None:
            self.mu = 0.1
        elif isinstance(mu, (float, int)):
            if mu >= 0.0:
                self.mu = mu
            else:
                raise Exception("mu must be a non-negative float")
        else:
            raise Exception("mu must be a non-negative float")

        if eta is None:
            self.eta = 0.1
        elif isinstance(eta, (float, int)):
            if eta >= 0.0:
                self.eta = eta
            else:
                raise Exception("eta must be a non-negative float")
        else:
            raise Exception("eta must be a non-negative float")
        
        if init_learner is None:
            self.init_learner = "mean"
        elif init_learner not in ["mean", "mapper"]:
            raise Exception("init_learner must be one of ['mean', 'mapper']")
        else:
            self.init_learner = init_learner

        if gain is None:
            self.gain = 0.3
        elif isinstance(gain, (float, int)):
            if 0.0 <= gain < 1.0:
                self.gain = gain
            else:
                raise Exception("gain must be a float in [0.0, 1.0)")
        else:
            raise Exception("gain must be a float in [0.0, 1.0)")

        if min_cluster_size is None:
            self.min_cluster_size = 5
        elif isinstance(min_cluster_size, int):
            if min_cluster_size > 0:
                self.min_cluster_size = min_cluster_size
            else:
                raise Exception("min_cluster_size must be a positive integer")
        else:
            raise Exception("min_cluster_size must be a positive integer")

        if min_samples is None:
            self.min_samples = 2
        elif isinstance(min_samples, int):
            if min_samples > 0:
                self.min_samples = min_samples
            else:
                raise Exception("min_samples must be a positive integer")
        else:
            raise Exception("min_samples must be a positive integer")

        if threshold is None:
            self.threshold = 0.5
        elif isinstance(threshold, (float, int)):
            if 0.0 <= threshold <= 1.0:
                self.threshold = threshold
            else:
                raise Exception("threshold must be a float in [0.0, 1.0]")
        else:
            raise Exception("threshold must be a float in [0.0, 1.0]")


        if adaptive_intervals is None:
            self.adaptive_intervals = False
        elif not isinstance(adaptive_intervals, bool):
            raise Exception("adaptive_intervals must be a boolean")
        else:
            self.adaptive_intervals = adaptive_intervals
        
        super().__init__(n_intervals=n_intervals, delta=delta)
        self._fitted = False

    def __sklearn_is_fitted__(self):
        return self._fitted

    def get_params(self, deep=True):
        return {
            "n_learners": self.n_learners,
            "regularization": self.regularization,
            "learning_rate": self.learning_rate,
            "mu": self.mu,
            "eta": self.eta,
            "cover": self.cover,
            "cluster": self.cluster,
            "type": self.type,
            "n_intervals": self.n_intervals,
            "gain": self.gain,
            "min_cluster_size": self.min_cluster_size,
            "min_samples": self.min_samples,
            "delta": self.delta,
            "init_learner": self.init_learner,
            "threshold": self.threshold,
        }

    def set_params(self, **parameters):
        for parameter, value in parameters.items():
            setattr(self, parameter, value)
        return self

    def calc_func_grads(self, f, y):
        if self.type == "regressor":
            if self.regularization is None:
                return f - y
            elif self.regularization == "l1":
                #TODO: Implement l1 reg
                return ones(shape=y.shape)
            elif self.regularization == "l2":
                #TODO: Implement l2 reg
                return (f - y) * (self.eta / (1.0 + self.eta))
        elif self.type == "binary:logistic":
            if self.regularization is None:
                return self.sigmoid(f) - y
            elif self.regularization == "l1":
                #TODO: Implement l1 reg
                return ones(shape=y.shape)
            elif self.regularization == "l2":
                #TODO: Implement l2 reg
                return ones(shape=y.shape)

    def calc_func_hess(self, f, y, eps_buffer=1e-7):
        if self.type == "regressor":
            if self.regularization is None:
                return ones(shape=y.shape)
            elif self.regularization == "l1":
                return ones(shape=y.shape)
            elif self.regularization == "l2":
                return self.eta / (1.0 + self.eta)
        elif self.type == "binary:logistic":
            if self.regularization is None:
                return self.sigmoid(f) * (1.0 - self.sigmoid(f))
            elif self.regularization == "l1":
                return ones(shape=y.shape)
            elif self.regularization == "l2":
                return ones(shape=y.shape)

    def fit(self, X, y, eps_buffer=1e-7):
        self._vectorized_sigmoid = vectorize(self.sigmoid)
        self._base_learners = []
        X = check_array(X, ensure_min_samples=2)
        y = check_array(y, ensure_min_samples=2,ensure_2d=False)
        unique_indices = unique(X, axis=0, return_index=True)[1]

        self.n_features_in_ = X.shape[1]
        delta, n_intervals = self._compute_optimal_parameters(
            X[unique_indices], y[unique_indices], eps_buffer=eps_buffer
        )
        gain = self.gain
        dist_matrix = pairwise_distances(X[unique_indices])

        if self.init_learner == "mean":
            from .init_learner import XGBMapperInitLearner
            self._base_learners.append(XGBMapperInitLearner(type=self.type,
                                                            threshold=self.threshold))
            self._base_learners[0].fit(X=X[unique_indices], y=y[unique_indices])
        elif self.init_learner == "mapper":
            self._base_learners.append(
                BaseMapper(
                    cover=self.cover,
                    cluster=self.cluster,
                    type=self.type,
                    n_intervals=n_intervals,
                    gain=gain,
                    min_cluster_size=self.min_cluster_size,
                    min_samples=self.min_samples,
                    delta=delta,
                    threshold=self.threshold,
                )
            )
            self._base_learners[0].X_unique_ind = unique_indices
            self._base_learners[0].X_unique_dist_matrix = dist_matrix
            self._base_learners[0].fit(
                X=X,
                y=y,
                eps_buffer=eps_buffer,
            )

        if self.type=='regressor':
            y_prev=self._base_learners[0].predict(X)
        elif self.type=='binary:logistic':
            y_prev=self._base_learners[0].predict_logits(X)

        for i in range(1, self.n_learners):
            self._base_learners.append(
                BaseMapper(
                    cover=self.cover,
                    cluster=self.cluster,
                    type="regressor",
                    n_intervals=self.n_intervals if not self.adaptive_intervals else None,
                    gain=self.gain,
                    min_cluster_size=self.min_cluster_size,
                    min_samples=self.min_samples,
                    delta=self.delta,
                    threshold=self.threshold,
                )
            )

            self._base_learners[i].X_unique_ind = unique_indices
            self._base_learners[i].X_unique_dist_matrix = dist_matrix
            # if self.type=='regressor':
            if i > 1:
                y_prev += self.learning_rate * self._base_learners[i - 1].predict(X)
            grads = self.calc_func_grads(y_prev, y)
            hess = self.calc_func_hess(y_prev, y, eps_buffer)
            target = (-1) * grads / hess
            # print(target.shape)
            self._base_learners[i].fit(
                X=X,
                y=target,
                eps_buffer=eps_buffer,
            )

        self._fitted = True
        return self

    def predict(self, X):
        X = check_array(X)
        if self.__sklearn_is_fitted__():
            out = zeros(X.shape[0])
            if self.type == "regressor":
                out += self._base_learners[0].predict(X)
            elif self.type == "binary:logistic":
                out += self._base_learners[0].predict_logits(X)
            for i in range(1, self.n_learners):
                out += self.learning_rate * self._base_learners[i].predict(X)
            if self.type == "regressor":
                return out
            elif self.type == "binary:logistic":
                return (self.sigmoid(out) > self.threshold).astype(int)
        else:
            raise Exception("Model has not been fit to any data yet.")
        
    def predict_proba(self, X):
        X = check_array(X)
        if self.type != "binary:logistic":
            raise Exception("Probability prediction is only supported for binary logistic regression.")
        if self.__sklearn_is_fitted__():
            out = self._base_learners[0].predict_logits(X)
            for i in range(1, self.n_learners):
                out += self.learning_rate * self._base_learners[i].predict(X)
            prob = self.sigmoid(out)
            return array([1 - prob, prob]).T
        else:
            raise Exception("Model has not been fit to any data yet.")

    def score(self, X, y):
        """
        Return the coefficient of determination R^2 of the prediction.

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
            raise ValueError("This mapper has not been fitted yet.")

        y_pred = self.predict(X)

        if self.type == "regressor":
            ss_res = sum((y - y_pred) ** 2)
            ss_tot = sum((y - mean(y)) ** 2)
            return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        elif self.type == "binary:logistic":
            # Accuracy for binary classification
            return mean(y_pred == y)

    def loss(self, X, y, eps=1e-7):
        yhat = self.predict(X)
        if self.type == "regressor":
            return mean((yhat - y) ** 2)
        elif self.type == "binary:logistic":
            return -mean(y * log(yhat + eps) + (1.0 - y) * log(1.0 - yhat + eps))

    def init_score(self, X, y):
        if self.type == "regressor":
            yhat = self._base_learners[0].predict(X)
            return 1.0 - (sum((yhat - y) ** 2) / sum((y - mean(y)) ** 2))
        elif self.type == "binary:logistic":
            yhat = self._base_learners[0].predict(X)
            return sum((yhat == y).astype(int)) / float(y.shape[0])
