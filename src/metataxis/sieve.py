"""ふるい：法と余りの組を、和・積・否定で組み合わせる。"""
import numpy as np


class Sieve:
    def __init__(self, test):
        self.test = test

    def __contains__(self, n):
        return bool(self.test(n))

    def __or__(self, other):
        return Sieve(lambda n: n in self or n in other)

    def __and__(self, other):
        return Sieve(lambda n: n in self and n in other)

    def __invert__(self):
        return Sieve(lambda n: n not in self)

    def points(self, lo, hi):
        """lo 以上 hi 以下の点。"""
        return np.array([n for n in range(lo, hi + 1) if n in self])


def residue(modulus, remainder):
    return Sieve(lambda n: (n - remainder) % modulus == 0)


def major_scale(tonic=0):
    """長音階を法 3 と法 4 だけで書いたふるい。"""
    t, f = (lambda r: residue(3, tonic + r)), (lambda r: residue(4, tonic + r))
    return (~t(2) & f(0)) | (~t(1) & f(1)) | (t(2) & f(2)) | (~t(0) & f(3))
