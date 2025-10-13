from ..base_mapper.base_class import BaseCompute
from numpy import mean, array, ones, mean, sum, log
from sklearn.utils import check_array


class XGBMapperInitLearner(BaseCompute):
    def __init__(self, type="regressor", threshold=0.5):
        self.type = type if type in ["regressor", "binary:logistic"] else "regressor"
        self.threshold = threshold if threshold > 0 and threshold < 1 else 0.5

    def __sklearn_is_fitted__(self):
        if hasattr(self, "_fitted") and self._fitted:
            return self._fitted
        else:
            return False

    def get_params(self, deep=True):
        return {"type": self.type}

    def set_params(self, **parameters):
        for parameter, value in parameters.items():
            setattr(self, parameter, value)
        return self

    def fit(self, X, y):
        X = check_array(X)
        self.n_features_in_ = X.shape[1]
        self._return_val = mean(y)
        self._fitted = True
        return self

    def predict(self, X):
        X = check_array(X)
        if self.__sklearn_is_fitted__():
            if self.type == "regressor":
                return self._return_val * ones(shape=X.shape[0])
            elif self.type == "binary:logistic":
                return (
                    self._return_val * ones(shape=X.shape[0]) > self.threshold
                ).astype(int)
        else:
            raise Exception("Model has not been fit to any data yet.")

    def predict_proba(self, X):
        X = check_array(X)
        if self.type != "binary:logistic":
            raise Exception("Probability prediction is only supported for binary logistic regression.")
        if self.__sklearn_is_fitted__():
            prob = self._return_val * ones(shape=X.shape[0])
            return array([1 - prob, prob]).T
        else:
            raise Exception("Model has not been fit to any data yet.")

    def predict_logits(self, X):
        X = check_array(X)
        if self.type != "binary:logistic":
            raise Exception(
                "Logit prediction is for logistic models only."
            )
        if self.__sklearn_is_fitted__():
            return self.inverse_sigmoid(self._return_val * ones(shape=X.shape[0]))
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
        if not self.__sklearn_is_fitted__():
            raise Exception("This mapper has not been fitted yet.")
        yhat = self.predict(X)
        if self.type == "regressor":
            return mean((yhat - y) ** 2)
        elif self.type == "binary:logistic":
            return -mean(y * log(yhat + eps) + (1.0 - y) * log(1.0 - yhat + eps))
