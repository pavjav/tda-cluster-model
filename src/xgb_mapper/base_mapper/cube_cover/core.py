from numpy import where, sum


"""
Custom implementation of cubical cover for Mapper construction.
"""

from gtda.mapper import CubicalCover


class ExclusiveCubicalCover(CubicalCover):
    # use this to exclude intervals that have no pre-image. HDBSCAN fails if there are zero sample preimages.
    def __init__(self, kind="uniform", n_intervals=10, overlap_frac=0.1):
        super().__init__(kind=kind, n_intervals=n_intervals, overlap_frac=overlap_frac)
        self.kind = kind
        self.n_intervals = n_intervals
        self.overlap_frac = overlap_frac

    def transform(self, X, y=None):
        tmp = super().transform(X)
        # return tmp
        return tmp[:, where(sum(tmp, axis=0) > 1)[0]]

    def _transform(self, X, y=None):
        tmp = super()._transform(X)
        # return tmp
        return tmp[:, where(sum(tmp, axis=0) > 1)[0]]
