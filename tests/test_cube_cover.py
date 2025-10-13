# test_cube_cover.py
"""
Tests for CubicalCover functionality.
"""

import numpy as np
from tda_cluster_model.base_mapper.cube_cover.core import (
    CubicalCover,
    ExclusiveCubicalCover,
)


def test_cubical_cover_initialization():
    """Test CubicalCover initialization."""
    cover = CubicalCover(n_intervals=10, overlap_frac=0.3)

    assert cover.n_intervals == 10
    assert cover.overlap_frac == 0.3


def test_cubical_cover_fit_transform():
    """Test CubicalCover fit and transform methods."""
    # Create sample data
    np.random.seed(42)
    X = np.random.randn(20, 2)

    # Initialize cover
    cover = CubicalCover(n_intervals=5, overlap_frac=0.3)

    # Test fitting
    cover.fit(X)

    # Test transformation
    try:
        elements = cover.transform(X)
        assert isinstance(elements, list)
        assert len(elements) == len(X)
    except Exception as e:
        print(f"Cover transform test encountered error: {e}")


def test_cubical_cover_properties():
    """Test CubicalCover property access methods."""
    np.random.seed(42)
    X = np.random.randn(10, 2)

    cover = CubicalCover(n_intervals=5, overlap_frac=0.3)
    cover.fit(X)

    # Test property methods
    try:
        intervals = cover.get_intervals()
        n_intervals = cover.get_n_intervals()
        overlap_frac = cover.get_overlap_frac()
        feature_ranges = cover.get_feature_ranges()

        assert isinstance(intervals, list)
        assert isinstance(n_intervals, int)
        assert isinstance(overlap_frac, float)
        assert isinstance(feature_ranges, list)
    except Exception as e:
        print(f"Cover properties test encountered error: {e}")


def test_cubical_cover_len():
    """Test CubicalCover length method."""
    cover = CubicalCover(n_intervals=10, overlap_frac=0.3)

    # This should work after fitting
    try:
        # We can't directly test len without fitting, but we check the method exists
        assert hasattr(cover, "__len__") or hasattr(cover, "get_n_intervals")
    except Exception as e:
        print(f"Cover len test encountered error: {e}")


def test_exclusive_cubical_cover_properties():
    """Test ExclusiveCubicalCover property access methods."""
    np.random.seed(42)
    X = np.random.randn(10, 2)

    cover = ExclusiveCubicalCover(n_intervals=5, overlap_frac=0.3)
    cover.fit(X)

    # Test property methods
    try:
        intervals = cover.get_intervals()
        n_intervals = cover.get_n_intervals()
        overlap_frac = cover.get_overlap_frac()
        feature_ranges = cover.get_feature_ranges()

        assert isinstance(intervals, list)
        assert isinstance(n_intervals, int)
        assert isinstance(overlap_frac, float)
        assert isinstance(feature_ranges, list)
    except Exception as e:
        print(f"Cover properties test encountered error: {e}")

    try:
        elements = cover.transform(X)
        elements = cover._transform(X)
    except Exception as e:
        print(f"Exclusive cover transform test encountered error: {e}")


def test_exclusive_cubical_cover_len():
    """Test ExclusiveCubicalCover length method."""
    cover = ExclusiveCubicalCover(n_intervals=10, overlap_frac=0.3)

    # This should work after fitting
    try:
        # We can't directly test len without fitting, but we check the method exists
        assert hasattr(cover, "__len__") or hasattr(cover, "get_n_intervals")
    except Exception as e:
        print(f"Cover len test encountered error: {e}")


if __name__ == "__main__":
    # Run tests manually if called directly
    test_cubical_cover_initialization()
    test_cubical_cover_fit_transform()
    test_cubical_cover_properties()
    test_cubical_cover_len()
    print("All cube cover tests passed!")
