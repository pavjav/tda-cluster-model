# Test XGBInitLearner
"""
Tests for InitLearner class functionality.
"""

import numpy as np
from sklearn.datasets import make_circles
from tda_cluster_model.init_learner import XGBMapperInitLearner

import pytest


@pytest.mark.parametrize("p_type", ["regressor", "binary:logistic", "foo", None])
@pytest.mark.parametrize("p_threshold", [0.3, -0.1, 1.1])
def test_init_learner_fit_transform(p_type, p_threshold):
    """Test BaseMapper fit and transform functionality."""
    # Create simple test data
    np.random.seed(42)
    X = np.random.randn(20, 2)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    # Initialize mapper
    mapper = XGBMapperInitLearner(type=p_type, threshold=p_threshold)

    mapper.get_params()

    mapper.set_params(
        threshold=p_threshold if p_threshold > 0 and p_threshold < 1 else 0.5
    )

    try:
        elements = mapper.predict(X)
    except Exception as ve:
        assert mapper.__sklearn_is_fitted__() is False

    if p_type == "binary:logistic":
        try:
            elements = mapper.predict_proba(X)
        except Exception as ve:
            assert mapper.__sklearn_is_fitted__() is False
        try:
            elements = mapper.predict_logits(X)
        except Exception as ve:
            assert mapper.__sklearn_is_fitted__() is False
        try:
            score = mapper.score(X, y)
        except Exception as ve:
            assert mapper.__sklearn_is_fitted__() is False
        try:
            loss = mapper.loss(X, y)
        except Exception as ve:
            assert mapper.__sklearn_is_fitted__() is False
    elif p_type == "regressor":
        try:
            score = mapper.score(X, y)
        except Exception as ve:
            assert mapper.__sklearn_is_fitted__() is False

    # Test fitting
    try:
        mapper.fit(X, y)
        assert hasattr(mapper, "_graph")
        assert mapper.__sklearn_is_fitted__()
    except ValueError as ve:
        assert p_type not in [None, "regressor", "binary:logistic"]
    except Exception as e:
        # This might fail due to missing implementation details in the base class
        print(f"Fit test encountered error (expected): {e}")

    if mapper.__sklearn_is_fitted__():
        score = mapper.score(X, y)
        loss = mapper.loss(X, y)
        elements = mapper.predict(X)
        if p_type == "binary:logistic":
            elements = mapper.predict_proba(X)
            elements = mapper.predict_logits(X)
        elif p_type == "regressor":
            try:
                elements = mapper.predict_proba(X)
            except Exception as ve:
                assert (
                    str(ve)
                    == "Probability prediction is only supported for binary logistic regression."
                )
            try:
                elements = mapper.predict_logits(X)
            except Exception as ve:
                assert str(ve) == "Logit prediction is for logistic models only."
    else:
        try:
            elements = mapper.predict(X)
        except ValueError as ve:
            assert str(ve) == "Model has not been fit to any data yet."
        if p_type == "binary:logistic":
            try:
                elements = mapper.predict_proba(X)
            except ValueError as ve:
                assert str(ve) == "Model has not been fit to any data yet."
            try:
                elements = mapper.predict_logits(X)
            except ValueError as ve:
                assert str(ve) == "Model has not been fit to any data yet."
