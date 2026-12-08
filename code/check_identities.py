"""Exact identities behind Sections 2-5.

(a) E_P(f) = q E_U E_{C_U}(f_U) and E_Q(f) = q E_U Var(f_U), identity (1) (Lemma 2.1)
(b) K(m+1)(I-Q)F_R formula (3), exact integers                            (Lemma 2.2)
(c) identity (4) E_{P_K}(f) = N(K-m)/(K(N-m)) E_S E_{P_S}(f|S)          (Lemma 3.1)
(d) E_S Var(f|S) >= K(N-m)/(N(K-m)) Var f                                 (Lemma 3.2)
(e) pi|F|^2, E_P(F) = q E[1-cos(2 pi D/K)], exact moments of D           (Proposition 4.1)
(f) 2K P = sum of clique all-ones matrices + m I, exact integers          (Lemma 5.1)
Output: data/identities.txt
"""
import itertools
import math
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain import P_matrix, Q_matrix, states  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'identities.txt')
log = []


def say(s):
    print(s, flush=True); log.append(s)


def dirichlet(M, f):
    """(1/2) sum_{A,B} pi(A) M(A,B) |f(A)-f(B)|^2 with uniform pi."""
    n = len(f)
    D = np.abs(f[:, None] - f[None, :]) ** 2
    return 0.5 * float(np.sum(M * D)) / n


def cyc_form(g):
    n = len(g)
    if n == 1:
        return 0.0
    # simple random walk on Z_n, steps +1/-1 with probability 1/2 (for n = 2 both go to the other point)
    return sum(abs(g[(i + 1) % n] - g[i]) ** 2 for i in range(n)) / (2 * n)


rng = np.random.default_rng(7)

# (a)
worst = 0.0
for K, m in ((7, 2), (8, 3), (9, 4), (7, 1), (6, 5), (10, 3)):
    S, idx, P = P_matrix(K, m); _, _, Q = Q_matrix(K, m)
    f = rng.standard_normal(len(S))
    q = (K - m) / K
    eu = ev = 0.0
    Us = list(itertools.combinations(range(K), m + 1))
    for U in Us:
        g = np.array([f[idx[tuple(x for x in U if x != y)]] for y in U])  # cyclic order = sorted order
        eu += cyc_form(g); ev += g.var()
    eu *= q / len(Us); ev *= q / len(Us)
    worst = max(worst, abs(dirichlet(P, f) - eu), abs(dirichlet(Q, f) - ev))
say(f'(a) Dirichlet representations: max abs error {worst:.2e}')
assert worst < 1e-12

# (b)
for K, m in ((7, 3), (8, 4), (9, 2), (6, 5)):
    S, idx = states(K, m)
    for j in range(0, m + 1):
        for R in itertools.combinations(range(K), j):
            R = set(R)
            for A in S:
                a = set(A)
                lhs = 0
                FA = int(R <= a)
                for x in a:
                    for y in range(K):
                        if y in a:
                            continue
                        B = (a - {x}) | {y}
                        lhs += FA - int(R <= B)
                rhs = j * (K - j + 1) * FA - (m - j + 1) * sum(int((R - {i}) <= a) for i in R)
                assert lhs == rhs, (K, m, R, A)
say('(b) K(m+1)(I-Q)F_R = j(K-j+1)F_R - (m-j+1) sum_i F_{R-i}: exact for (K,m) in (7,3),(8,4),(9,2),(6,5), all R, all A')

# (c), (d)
for K, m, N in ((9, 3, 5), (10, 4, 7), (11, 2, 4), (9, 3, 8), (10, 5, 6), (12, 3, 4)):
    S_K, idx_K, P_K = P_matrix(K, m)
    S_N, idx_N, P_N = P_matrix(N, m)
    f = rng.standard_normal(len(S_K))
    lhs = dirichlet(P_K, f)
    acc = 0.0; vacc = 0.0; cnt = 0
    for Sset in itertools.combinations(range(K), N):
        pos = {x: i for i, x in enumerate(Sset)}
        g = np.array([f[idx_K[tuple(Sset[i] for i in B)]] for B in S_N])
        acc += dirichlet(P_N, g); vacc += g.var(); cnt += 1
    rhs = N * (K - m) / (K * (N - m)) * acc / cnt
    ratio = (vacc / cnt) / f.var()
    bound = K * (N - m) / (N * (K - m))
    say(f'(c,d) K={K} m={m} N={N}: identity error {abs(lhs-rhs):.2e}; E_S Var(f|S)/Var f = {ratio:.6f} >= {bound:.6f}')
    assert abs(lhs - rhs) < 1e-12 and ratio >= bound - 1e-12
# (d) sharpness: the bound is attained by one-site functions f(A) = 1{x in A}
K, m, N = 10, 3, 6
S_K, idx_K = states(K, m)
f = np.array([1.0 if 0 in A else 0.0 for A in S_K])
vacc = cnt = 0
for Sset in itertools.combinations(range(K), N):
    g = np.array([f[idx_K[tuple(Sset[i] for i in B)]] for B in itertools.combinations(range(N), m)])
    vacc += g.var(); cnt += 1
say(f'(d) one-site indicator, K=10 m=3 N=6: ratio {vacc/cnt/f.var():.10f}, bound {K*(N-m)/(N*(K-m)):.10f}')

# (e)
for K, m in ((8, 3), (9, 4), (7, 2), (11, 5), (10, 1)):
    S, idx, P = P_matrix(K, m)
    F = np.array([sum(np.exp(2j * np.pi * x / K) for x in A) for A in S])
    q = (K - m) / K
    pD = [math.comb(K - 1 - d, m - 1) / math.comb(K - 1, m) for d in range(1, K)]
    EF = q * sum(p * (1 - math.cos(2 * math.pi * d / K)) for d, p in zip(range(1, K), pD))
    err1 = abs(np.mean(F)) + abs(np.mean(np.abs(F) ** 2) - m * (K - m) / (K - 1))
    err2 = abs(dirichlet(P, F) - EF)
    say(f'(e) K={K} m={m}: |pi F| + |pi|F|^2 - m(K-m)/(K-1)| = {err1:.1e}; |E_P(F) - q E[1-cos]| = {err2:.1e}')
    assert err1 < 1e-10 and err2 < 1e-12
for K in range(2, 30):
    for m in range(1, K):
        tot = math.comb(K - 1, m)
        pD = {d: Fraction(math.comb(K - 1 - d, m - 1), tot) for d in range(1, K - m + 1)}
        assert sum(pD.values()) == 1
        ED = sum(d * p for d, p in pD.items()); ED2 = sum(d * d * p for d, p in pD.items())
        assert ED == Fraction(K, m + 1)
        assert ED2 == Fraction(K * (2 * K - m), (m + 1) * (m + 2))
        assert sum(d * (d - 1) * p for d, p in pD.items()) == Fraction(2 * K * (K - m - 1), (m + 1) * (m + 2))
say('(e) E D = K/(m+1), E D^2 = K(2K-m)/((m+1)(m+2)), E D(D-1) = 2K(K-m-1)/((m+1)(m+2)): exact for all 1 <= m < K <= 29')

# (f)
for K, m in ((7, 2), (8, 3), (9, 4), (6, 5), (10, 3), (8, 2)):
    S, idx, P = P_matrix(K, m, exact=True)
    n = len(S)
    M = [[0] * n for _ in range(n)]
    for i in range(n):
        M[i][i] += m
    nclq = 0
    for B in itertools.combinations(range(K), m - 1):
        b = sorted(B)
        arcs = []
        if len(b) == 1:
            arcs.append([x for x in range(K) if x != b[0]])
        else:
            for t in range(len(b)):
                lo, hi = b[t], b[(t + 1) % len(b)]
                arc = []; x = (lo + 1) % K
                while x != hi:
                    arc.append(x); x = (x + 1) % K
                if arc:
                    arcs.append(arc)
        for arc in arcs:
            members = [idx[tuple(sorted(set(B) | {x}))] for x in arc]
            nclq += 1
            for u in members:
                for v in members:
                    M[u][v] += 1
    ok = all(M[i][j] == 2 * K * P[i][j] for i in range(n) for j in range(n))
    say(f'(f) K={K} m={m}: 2K P == sum of {nclq} clique all-ones matrices + m I exactly: {ok}')
    assert ok

with open(OUT, 'w') as fh:
    fh.write('\n'.join(log) + '\n')
print('all identity checks passed')
