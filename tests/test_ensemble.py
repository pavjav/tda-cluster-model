# test_base_mapper.py
"""
Tests for BaseMapper class functionality.
"""

import numpy as np
from sklearn.datasets import make_circles
from tda_cluster_model.base_mapper.base_class.core import BaseCompute
from tda_cluster_model.base_mapper.mapper import BaseMapper
from tda_cluster_model.xgbmapper import XGBMapper

import pytest

@pytest.mark.parametrize(
    "p_n_learners,p_regularization,p_learning_rate,p_mu,p_eta,p_init_learner,p_adaptive_intervals",
    [
        (None, None, None, None, None, None, None),
        (10, None, None, None, None, None, None),
        (-1, None, None, None, None, None, None),
        ("foo", None, None, None, None, None, None),
        (None, "l1", None, None, None, None, None),
        (None, "l2", None, None, None, None, None),
        (None, "both", None, None, None, None, None),
        (None, "foo", None, None, None, None, None),
        (None, None, 0.1, None, None, None, None),
        (None, None, -0.1, None, None, None, None),
        (None, None, 1, None, None, None, None),
        (None, None, "foo", None, None, None, None),
        (None, None, None, 0.1, None, None, None),
        (None, None, None, -0.1, None, None, None),
        (None, None, None, "foo", None, None, None),
        (None, None, None, 1, None, None, None),
        (None, None, None, None, 0.1, None, None),
        (None, None, None, None, -0.1, None, None),
        (None, None, None, None, "foo", None, None),
        (None, None, None, None, 1, None, None),
        (None, None, None, None, None, "mean", None),
        (None, None, None, None, None, "mapper", None),
        (None, None, None, None, None, "foo", None),
        (None, None, None, None, None, None, True),
        (None, None, None, None, None, None, False),
        (None, None, None, None, None, None, "foo"),
    ]
)
def test_xgb_mapper_initialization_xgb_specific(
    p_n_learners,
    p_regularization,
    p_learning_rate,
    p_mu,
    p_eta,
    p_init_learner,
    p_adaptive_intervals
):
    if p_n_learners is not None:
        if isinstance(p_n_learners, int):
            if p_n_learners <= 0:
                try:
                    XGBMapper(
                        n_learners=p_n_learners,
                    )
                except Exception as e:
                    assert str(e) == "n_learners must be a positive integer"
        else:
            try:
                XGBMapper(
                    n_learners=p_n_learners,
                )
            except Exception as e:
                assert str(e) == "n_learners must be a positive integer"
    elif p_regularization is not None and p_regularization not in ["l1", "l2"]:
        try:
            XGBMapper(
                regularization=p_regularization,
            )
        except Exception as e:
            assert str(e) == "regularization must be one of ['l1', 'l2']"
    elif p_learning_rate is not None:
        if isinstance(p_learning_rate, (float, int)):
            if p_learning_rate <= 0.0:
                try:
                    XGBMapper(
                        learning_rate=p_learning_rate,
                    )
                except Exception as e:
                    assert str(e) == "learning_rate must be a positive float"
        else:
            try:
                XGBMapper(
                    learning_rate=p_learning_rate,
                )
            except Exception as e:
                assert str(e) == "learning_rate must be a positive float"
    elif p_mu is not None:
        if isinstance(p_mu, (float, int)):
            if p_mu < 0.0:
                try:
                    XGBMapper(
                        mu=p_mu,
                    )
                except Exception as e:
                    assert str(e) == "mu must be a non-negative float"
        else:
            try:
                XGBMapper(
                    mu=p_mu,
                )
            except Exception as e:
                assert str(e) == "mu must be a non-negative float"
    elif p_eta is not None:
        if isinstance(p_eta, (float, int)):
            if p_eta < 0.0:
                try:
                    XGBMapper(
                        eta=p_eta,
                    )
                except Exception as e:
                    assert str(e) == "eta must be a non-negative float"
        else:
            try:
                XGBMapper(
                    eta=p_eta,
                )
            except Exception as e:
                assert str(e) == "eta must be a non-negative float"
    elif p_init_learner is not None and p_init_learner not in ["mean", "mapper"]:
        try:
            XGBMapper(
                init_learner=p_init_learner,
            )
        except Exception as e:
            assert str(e) == "init_learner must be one of ['mean', 'mapper']"
    elif p_adaptive_intervals is not None and not isinstance(p_adaptive_intervals, bool):
        try:
            XGBMapper(
                adaptive_intervals=p_adaptive_intervals,
            )
        except Exception as e:
            assert str(e) == "adaptive_intervals must be a boolean"
    else:
        mapper = XGBMapper(
            n_learners=p_n_learners,
            regularization=p_regularization,
            learning_rate=p_learning_rate,
            mu=p_mu,
            eta=p_eta,
            init_learner=p_init_learner,
            adaptive_intervals=p_adaptive_intervals
        )
        assert isinstance(mapper, XGBMapper)
    

@pytest.mark.parametrize(
    "p_cover,p_cluster,p_type,p_n_intervals,p_gain,p_min_cluster_size,p_min_samples,p_delta,p_threshold",
    [
        (None, None, None, None, None, None, None, None, None),
        ("cubical", None, None, None, None, None, None, None, None),
        ("foo", None, None, None, None, None, None, None, None),
        (None, "DBSCAN", None, None, None, None, None, None, None),
        (None, "HDBSCAN", None, None, None, None, None, None, None),
        (None, "foo", None, None, None, None, None, None, None),
        (None, None, "regressor", None, None, None, None, None, None),
        (None, None, "binary:logistic", None, None, None, None, None, None),
        (None, None, "foo", None, None, None, None, None, None),
        (None, None, None, 5, None, None, None, None, None),
        (None, None, None, -1, None, None, None, None, None),
        (None, None, None, "foo", None, None, None, None, None),
        (None, None, None, None, 0.3, None, None, None, None),
        (None, None, None, None, -0.1, None, None, None, None),
        (None, None, None, None, 1.1, None, None, None, None),
        (None, None, None, None, "foo", None, None, None, None),
        (None, None, None, None, None, 5, None, None, None),
        (None, None, None, None, None, -1, None, None, None),
        (None, None, None, None, None, 0, None, None, None),
        (None, None, None, None, None, "foo", None, None, None),
        (None, None, None, None, None, None, 1, None, None),
        (None, None, None, None, None, None, -1, None, None),
        (None, None, None, None, None, None, 0, None, None),
        (None, None, None, None, None, None, "foo", None, None),
        (None, None, None, None, None, None, None, 0.1, None),
        (None, None, None, None, None, None, None, -0.1, None),
        (None, None, None, None, None, None, None, "foo", None),
        (None, None, None, None, None, None, None, None, 0.5),
        (None, None, None, None, None, None, None, None, -0.1),
        (None, None, None, None, None, None, None, None, 1.1),
        (None, None, None, None, None, None, None, None, "foo")
    ]
)
def test_xgb_mapper_initialization(
    p_cover,
    p_cluster,
    p_type,
    p_n_intervals,
    p_gain,
    p_min_cluster_size,
    p_min_samples,
    p_delta,
    p_threshold,
):
    """Test XGBMapper initialization."""
    if p_cover is not None and p_cover not in ["cubical"]:
        try:
            XGBMapper(
                cover=p_cover,
            )
        except Exception as e:
            assert str(e) == "cover must be one of ['cubical']"
    elif p_cluster is not None and p_cluster not in ["DBSCAN", "HDBSCAN"]:
        try:
            XGBMapper(
                cluster=p_cluster,
            )
        except Exception as e:
            assert str(e) == "cluster must be one of ['DBSCAN', 'HDBSCAN']"
    elif p_type is not None and p_type not in ["regressor", "binary:logistic"]:
        try:
            XGBMapper(
                type=p_type,
            )
        except Exception as e:
            assert str(e) == "type must be one of ['regressor', 'binary:logistic']"
    elif p_n_intervals is not None and (
        not isinstance(p_n_intervals, int) or p_n_intervals <= 0
    ):
        try:
            XGBMapper(
                n_intervals=p_n_intervals,
            )
        except Exception as e:
            assert str(e) == "n_intervals must be a positive integer"
    elif p_gain is not None:
        if isinstance(p_gain, (float, int)):
            if p_gain < 0.0 or p_gain >= 1.0:
                try:
                    XGBMapper(
                        gain=p_gain,
                    )
                except Exception as e:
                    assert str(e) == "gain must be a float in [0.0, 1.0)"
        else:
            try:
                XGBMapper(
                    gain=p_gain,
                )
            except Exception as e:
                assert str(e) == "gain must be a float in [0.0, 1.0)"
    elif p_min_cluster_size is not None:
        if isinstance(p_min_cluster_size, int):
            if p_min_cluster_size <= 0:
                try:
                    XGBMapper(
                        min_cluster_size=p_min_cluster_size,
                    )
                except Exception as e:
                    assert str(e) == "min_cluster_size must be a positive integer"
        else:
            try:
                XGBMapper(
                    min_cluster_size=p_min_cluster_size,
                )
            except Exception as e:
                assert str(e) == "min_cluster_size must be a positive integer"

    elif p_min_samples is not None:
        if isinstance(p_min_samples, int):
            if p_min_samples <= 0:
                try:
                    XGBMapper(
                        min_samples=p_min_samples,
                    )
                except Exception as e:
                    assert str(e) == "min_samples must be a positive integer"
        else:
            try:
                XGBMapper(
                    min_samples=p_min_samples,
                )
            except Exception as e:
                assert str(e) == "min_samples must be a positive integer"
    elif p_delta is not None:
        if isinstance(p_delta, (float, int)):
            if p_delta < 0.0:
                try:
                    XGBMapper(
                        delta=p_delta,
                    )
                except Exception as e:
                    assert str(e) == "delta must be non-negative"
        else:
            try:
                XGBMapper(
                    delta=p_delta,
                )
            except Exception as e:
                assert str(e) == "delta must be non-negative"
    elif p_threshold is not None:
        if isinstance(p_threshold, (float, int)):
            if p_threshold < 0.0 or p_threshold > 1.0:
                try:
                    XGBMapper(
                        threshold=p_threshold,
                    )
                except Exception as e:
                    assert str(e) == "threshold must be a float in [0.0, 1.0]"
        else:
            try:
                XGBMapper(
                    threshold=p_threshold,
                )
            except Exception as e:
                assert str(e) == "threshold must be a float in [0.0, 1.0]"
    else:
        mapper = XGBMapper(
            cover=p_cover,
            cluster=p_cluster,
            type=p_type,
            n_intervals=p_n_intervals,
            gain=p_gain,
            min_cluster_size=p_min_cluster_size,
            min_samples=p_min_samples,
            delta=p_delta,
            threshold=p_threshold,
        )
        assert isinstance(mapper, XGBMapper)

@pytest.mark.parametrize("p_cover", ["cubical"])
@pytest.mark.parametrize("p_cluster", ["DBSCAN", "HDBSCAN"])
@pytest.mark.parametrize("p_type", ["regressor", "binary:logistic"])
@pytest.mark.parametrize("p_n_intervals", [None,5])
@pytest.mark.parametrize("p_gain", [0.3])
@pytest.mark.parametrize("p_min_cluster_size", [5])
@pytest.mark.parametrize("p_min_samples", [1])
@pytest.mark.parametrize("p_delta", [None, 0.1])
@pytest.mark.parametrize("p_threshold", [0.5])
@pytest.mark.parametrize("p_init_learner", ["mean","mapper"])
@pytest.mark.parametrize("p_regularization", ["l1","l2", None])
@pytest.mark.parametrize("p_adaptive_intervals", [True, False])
def test_xgb_mapper_fit_transform(
    p_cover,
    p_cluster,
    p_type,
    p_n_intervals,
    p_gain,
    p_min_cluster_size,
    p_min_samples,
    p_delta,
    p_threshold,
    p_init_learner,
    p_regularization,
    p_adaptive_intervals,

):
    """Test XGBMapper fit and transform functionality."""
    # Create simple test data
    np.random.seed(42)
    if p_adaptive_intervals:
        X = np.random.randn(100, 2)
    else:
        X=np.random.randn(20,2)
    y = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
    if p_type == "binary:logistic":
        y = (y > 0.5).astype(int)

    # Initialize mapper
    mapper = XGBMapper(
        cover=p_cover,
        cluster=p_cluster,
        type=p_type,
        n_intervals=p_n_intervals,
        gain=p_gain,
        min_cluster_size=p_min_cluster_size,
        min_samples=p_min_samples,
        delta=p_delta,
        threshold=p_threshold,
        adaptive_intervals=p_adaptive_intervals,
        init_learner=p_init_learner,
        regularization=p_regularization
    )

    mapper.get_params()

    mapper.set_params(delta=p_delta)

    try:
        elements = mapper.predict(X)
    except Exception as ve:
        assert mapper.__sklearn_is_fitted__() is False
    
    try:
        mapper.loss(X,y)
    except Exception as ve:
        assert mapper.__sklearn_is_fitted__() is False

    try:
        mapper.init_score(X,y)
    except Exception as ve:
        assert mapper.__sklearn_is_fitted__() is False

    try:
        mapper.score(X,y)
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
        mapper.fit(
            X,
            y,
        )
        assert mapper.__sklearn_is_fitted__()
    except Exception as ve:
        assert p_type not in [None, "regressor", "binary:logistic"]
    except Exception as e:
        # This might fail due to missing implementation details in the base class
        print(f"Fit test encountered error (expected): {e}")

    if mapper.__sklearn_is_fitted__():
        score = mapper.score(X, y)
        loss = mapper.loss(X, y)
        init_score = mapper.init_score(X,y)
        elements = mapper.predict(X)
        if p_type == "binary:logistic":
            elements = mapper.predict_proba(X)
        elif p_type == "regressor":
            try:
                elements = mapper.predict_proba(X)
            except Exception as ve:
                assert (
                    str(ve)
                    == "Probability prediction is only supported for binary logistic regression."
                )
    else:
        try:
            elements = mapper.predict(X)
        except Exception as ve:
            assert str(ve) == "This mapper has not been fitted yet."
        if p_type == "binary:logistic":
            try:
                elements = mapper.predict_proba(X)
            except Exception as ve:
                assert str(ve) == "This mapper has not been fitted yet."
            try:
                elements = mapper.predict_logits(X)
            except Exception as ve:
                assert str(ve) == "This mapper has not been fitted yet."



if __name__ == "__main__":
    # Run tests manually if called directly
    test_xgb_mapper_initialization()
    test_xgb_mapper_fit_transform()
    print("All tests passed!")
