"""Bounded histories for long-running streams.

A conversation can run for hours. What the send decision reads is only the present: the last few chunks of encoder codes, the frames since the oldest word that
is still being spelled out, the last three seconds of the turn head's output. Everything older is dead weight (and, when a list is re-scanned on every call,
a cost that grows with the length of the call). `Hist` and `Frames` keep the absolute indices the code already uses (frame 5000 is still frame 5000 after the
first 4000 were dropped) while letting the old head go, so memory and per-call work stay flat however long the stream runs.
"""
import numpy as np


class Hist:
    """a list with absolute indices whose old head can be dropped: `len` and indices count from the start of the stream, `trim(i)` forgets everything before i.
    strict=True (internal use): a slice that reaches below the retained part raises instead of quietly returning less.
    strict=False (the per-frame outputs a caller reads): integer indices raise IndexError if the frame was dropped, slices return the retained part."""
    __slots__ = ("a", "o", "strict")

    def __init__(self, strict=True):
        self.a = []; self.o = 0; self.strict = strict

    def __len__(self):
        return self.o + len(self.a)

    def append(self, x):
        self.a.append(x)

    def extend(self, xs):
        self.a.extend(xs)

    def __iadd__(self, xs):
        self.a.extend(xs); return self

    def __iter__(self):
        return iter(self.a)

    def __getitem__(self, i):
        if isinstance(i, slice):
            lo, hi, st = i.indices(len(self))
            if st != 1:
                raise ValueError("Hist slices take no step")
            if lo < self.o and hi > lo and self.strict:
                raise IndexError(f"frames {lo}..{self.o - 1} were dropped from this history (it starts at {self.o})")
            return self.a[max(lo, self.o) - self.o:max(hi, self.o) - self.o]
        n = len(self)
        j = i + n if i < 0 else i
        if j < self.o or j >= n:
            raise IndexError(f"index {i} is outside the retained history [{self.o}, {n})")
        return self.a[j - self.o]

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.a, dtype=dtype)

    def trim(self, before):
        """forget every item with an absolute index below `before`"""
        k = min(before, len(self)) - self.o
        if k > 0:
            del self.a[:k]; self.o += k

    def with_tail(self, end, extra):
        """a copy that keeps the items below absolute index `end` and continues with `extra` (the probe's provisional frames)"""
        h = Hist(self.strict); h.o = self.o; h.a = self.a[:max(end - self.o, 0)] + list(extra)
        return h


class Frames:
    """a read-only window onto the most recent rows of a growing array: `x` holds absolute rows o .. o+len(x)-1; `len` and indices are absolute"""
    __slots__ = ("x", "o")

    def __init__(self, x, o=0):
        self.x = x; self.o = o

    def __len__(self):
        return self.o + len(self.x)

    def __getitem__(self, i):
        if isinstance(i, slice):
            lo, hi, st = i.indices(len(self))
            if st != 1:
                raise ValueError("Frames slices take no step")
            if lo < self.o and hi > lo:
                raise IndexError(f"rows {lo}..{self.o - 1} were dropped (the window starts at {self.o})")
            return self.x[max(lo, self.o) - self.o:max(hi, self.o) - self.o]
        idx = np.asarray(i)
        if idx.size and int(idx.min()) < self.o:
            raise IndexError(f"row {int(idx.min())} was dropped (the window starts at {self.o})")
        return self.x[idx - self.o]
