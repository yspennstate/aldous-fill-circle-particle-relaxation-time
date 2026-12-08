"""Transition matrices for the m-particle process on the K-cycle (Aldous-Fill, Example 14.32).

States are m-subsets of {0,...,K-1}. One step: pick a uniform site y; if y is occupied do
nothing; otherwise pick a fair direction and move the first particle met in that direction
to y.  Q is the comparison kernel: the same holding branch, but the vacancy of U = A + y
is refreshed uniformly over U.
"""
import itertools
import math
from fractions import Fraction

import numpy as np


def states(K, m):
    S = list(itertools.combinations(range(K), m))
    return S, {s: i for i, s in enumerate(S)}


def moves(K, A):
    """Yield (target y, direction d, donor x) for every empty target of configuration A."""
    a = set(A)
    for y in range(K):
        if y in a:
            continue
        for d in (1, -1):
            x = (y + d) % K
            while x not in a:
                x = (x + d) % K
            yield y, d, x


def P_matrix(K, m, exact=False):
    S, idx = states(K, m)
    n = len(S)
    if exact:
        P = [[Fraction(0)] * n for _ in range(n)]
        w, w2 = Fraction(1, K), Fraction(1, 2 * K)
    else:
        P = np.zeros((n, n))
        w, w2 = 1.0 / K, 1.0 / (2 * K)
    for A in S:
        i = idx[A]
        P[i][i] += m * w
        a = set(A)
        for y, d, x in moves(K, A):
            B = tuple(sorted((a - {x}) | {y}))
            P[i][idx[B]] += w2
    return S, idx, P


def Q_matrix(K, m):
    S, idx = states(K, m)
    n = len(S)
    Q = np.zeros((n, n))
    for A in S:
        i = idx[A]
        a = set(A)
        Q[i, i] += m / K
        for y in range(K):
            if y in a:
                continue
            for x in list(a) + [y]:
                B = tuple(sorted((a | {y}) - {x}))
                Q[i, idx[B]] += 1.0 / (K * (m + 1))
    return S, idx, Q


def P_sparse(K, m):
    """Row/col/value arrays of P (for matrix-free products when C(K,m) is large)."""
    S, idx = states(K, m)
    rows, cols, vals = [], [], []
    for A in S:
        i = idx[A]
        rows.append(i); cols.append(i); vals.append(m / K)
        a = set(A)
        for y, d, x in moves(K, A):
            B = tuple(sorted((a - {x}) | {y}))
            rows.append(i); cols.append(idx[B]); vals.append(1.0 / (2 * K))
    return S, idx, np.array(rows), np.array(cols), np.array(vals)


def a_m(m):
    return 1.0 - math.cos(2 * math.pi / (m + 1))


def lower_bound(K, m):
    return m * (m + 1) * (m + 2) * K ** 2 / (2 * math.pi ** 2 * (K - 1) * (2 * K - m))


def upper_bound(m):
    return (m + 1) / a_m(m)
