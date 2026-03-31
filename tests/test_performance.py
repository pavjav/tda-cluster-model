# Test XGBInitLearner
"""
Tests for Basic Performance.
"""

import numpy as np
from sklearn.datasets import make_circles
from xgb_mapper.base_mapper import BaseMapper


def test_performance_simple():
    """Test performance on simple dataset."""
    # Create simple test data
    np.random.seed(42)
    X,_ = make_circles(n_samples=5000, noise=0.05, factor=0.3)
    y=np.sqrt(X[:,0]**2+X[:,1]**2)
    
    # Initialize mapper
    mapper = BaseMapper(cluster="HDBSCAN",
                        type="regressor")

    # Fit the model
    mapper.fit(X, y)

    # Predict
    elements = mapper.predict(X)

    # Score
    score = mapper.score(X, y)
    loss = mapper.loss(X, y)

    assert len(elements) == len(y)
    assert 0.97 <= score <= 1
    assert 0 <= loss <= 0.01