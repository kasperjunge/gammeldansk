"""Small in-memory stand-ins used by several tests."""

import numpy as np


class FakeFeed:
    """Deterministic documents: genre g, group i holds docs of varying length."""

    def __init__(self, groups=None, vocab=1000, docs=12):
        self.groups = groups or {"a": 5, "b": 3, "c": 2}
        self.vocab, self.docs = vocab, docs
        self.reads = 0
        self.prefetched = []

    def group_count(self, genre):
        return self.groups[genre]

    def documents(self, genre, group):
        self.reads += 1
        rng = np.random.default_rng([ord(genre[0]), group])
        return [rng.integers(1, self.vocab, size=rng.integers(5, 200)).astype(np.int32)
                for _ in range(self.docs)]

    def prefetch(self, genre, group):
        self.prefetched.append((genre, group))
