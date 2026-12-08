"""Certificates for the log-Sobolev lower bound (Section 7, Theorem 1.4).

(i)   identity (8) for the trial function, checked by brute force against the chain at small
      sizes with arbitrary interval lengths and weights;
(ii)  an exact dynamic programme for the right side of (7.2) over interval occupation counts,
      validated against (i) and then evaluated for the actual construction at K = 1025 m^3;
(iii) the counting constants used in the proof: s >= 1024, |n_j - s a_j^2| <= 1,
      sum a_j^2 <= m^3/10, collision probability < 1/128, at least half of the a_j >= k/4.
Output: data/lsi_trial.csv, data/lsi_constants.txt
"""
import csv
import itertools
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain import moves, a_m  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


def layout(K, m, lengths=None):
    """Pins D = {0..m-k-1}; intervals of the given lengths follow in increasing order."""
    k = m // 2
    d = m - k
    if lengths is None:
        a = [min(j, k + 1 - j) for j in range(1, k + 1)]
        s = (K - d) / sum(x * x for x in a)
        n = [math.floor(s * x * x) for x in a]
        rem = (K - d) - sum(n)
        for j in range(rem):
            n[j] += 1
        assert all(abs(n[j] - s * a[j] ** 2) <= 1 for j in range(k))
        b = [math.sqrt(nj / s) for nj in n]
    else:
        n = list(lengths); s = None; a = None
        b = [random.uniform(0.3, 3.0) for _ in n]
    assert sum(n) == K - d
    site_int = {}
    if lengths is not None:            # per-site map only for the small brute-force cases
        x = d
        for j, nj in enumerate(n):
            for _ in range(nj):
                site_int[x] = j; x += 1
    return k, d, n, b, site_int, s, a


def dp_quotient(K, m, n, b):
    """E_P(f)/pi(f^2) = (q/2) E_nu sum (dv)^2 / E_nu sum v^2, exactly, via occupation counts."""
    k = len(n); c_tot = k + 1
    bb = np.array([0.0] + list(b))                 # index 0 = pins, value 0
    Z = np.zeros((c_tot + 1, k + 1)); S1 = np.zeros_like(Z); S2 = np.zeros_like(Z)
    Z[0, 0] = 1.0
    sigma = max(nj / (bj * bj) for nj, bj in zip(n, b))   # global rescaling of the site weights w^2 = 1/b^2
    for j in range(1, k + 1):
        nj, bj = n[j - 1], bb[j]
        nZ, nS1, nS2 = Z.copy(), S1.copy(), S2.copy()
        g = 1.0
        for c in range(1, c_tot + 1):
            if c > nj:
                break
            g *= (nj - c + 1) / (c * bj * bj * sigma)   # C(nj,c) (w^2/sigma)^c
            jump = (bj - bb) ** 2                   # increment from last nonempty interval l to j
            for c0 in range(0, c_tot + 1 - c):
                z = Z[c0]
                tot = z.sum()
                if tot == 0:
                    continue
                nZ[c0 + c, j] += g * tot
                nS1[c0 + c, j] += g * (S1[c0].sum() + tot * c * bj * bj)
                nS2[c0 + c, j] += g * (S2[c0].sum() + (z * jump).sum())
        Z, S1, S2 = nZ, nS1, nS2
    z = Z[c_tot]; num = (S2[c_tot] + z * bb ** 2).sum(); den = S1[c_tot].sum()
    q = (K - m) / K
    return 0.5 * q * num / den


def brute_quotient(K, m, d, b, site_int):
    D = set(range(d))
    w = {x: 1.0 / b[j] for x, j in site_int.items()}

    def f(A):
        if not D <= set(A):
            return 0.0
        return math.prod(w[x] for x in A if x not in D)
    nK = math.comb(K, m)
    rest = [x for x in range(K) if x not in D]
    E = 0.0; F2 = 0.0
    for T in itertools.combinations(rest, m - d):
        A = tuple(sorted(D | set(T)))
        fa = f(A); F2 += fa * fa
        a = set(A)
        for y, dd, x in moves(K, A):
            B = tuple(sorted((a - {x}) | {y}))
            fb = f(B)
            # count each unordered pair once from the support side
            if D <= set(B):
                E += 0.5 * (fa - fb) ** 2 / (2 * K)
            else:
                E += (fa - fb) ** 2 / (2 * K)
    # E above = sum_{A in supp} sum_B P(A,B)(f(A)-f(B))^2 with pairs inside the support halved
    return (0.5 * E * 2 / nK) / (F2 / nK)


log = []
random.seed(3)
for K, m, lengths in ((16, 8, (3, 3, 2, 4)), (17, 9, (2, 4, 3, 3)), (18, 8, (5, 2, 4, 3)), (15, 6, (4, 4, 4))):
    k, d, n, b, site_int, _, _ = layout(K, m, lengths)
    bq = brute_quotient(K, m, d, b, site_int)
    dq = dp_quotient(K, m, n, b)
    log.append(f'(i,ii) K={K} m={m} lengths={lengths}: brute force {bq:.12f}, identity (8) via DP {dq:.12f}')
    print(log[-1], flush=True)
    assert abs(bq - dq) < 1e-10 * max(1, bq)

rows = []
for m in list(range(8, 41)) + [48, 56, 64, 80, 96, 128, 160, 200]:
    K = 1025 * m ** 3
    k, d, n, b, site_int, s, a = layout(K, m)
    quot = dp_quotient(K, m, n, b)
    supp = -sum(math.log((m - i) / (K - i)) for i in range(d))     # -log pi(D subset A)
    B_low = supp / quot
    B_up = (m + 1) / a_m(m) * (2 / math.log(2)) * math.log(K * K / (m * (K - m)))
    rows.append(dict(m=m, k=k, K=K, s=f'{s:.1f}', quotient=f'{quot:.6e}', quotient_times_k2=f'{quot*k*k:.4f}',
                     support_entropy=f'{supp:.4f}', B_lower=f'{B_low:.4e}', B_upper=f'{B_up:.4e}',
                     B_lower_over_m3logKm=f'{B_low/(m**3*math.log(K/m)):.4f}'))
    print(rows[-1], flush=True)
with open(os.path.join(DATA, 'lsi_trial.csv'), 'w', newline='') as fh:
    wtr = csv.DictWriter(fh, fieldnames=list(rows[0])); wtr.writeheader(); wtr.writerows(rows)

# (iii) constants
smin = (None, 1e300); worst_sum = 0; worst_coll = 0
for m in range(8, 3000):
    k = m // 2
    a = [min(j, k + 1 - j) for j in range(1, k + 1)]
    sa = sum(x * x for x in a)
    worst_sum = max(worst_sum, sa / m ** 3)
    s = (1025 * m ** 3 - (m - k)) / sa
    if s < smin[1]:
        smin = (m, s)
    worst_coll = max(worst_coll, 2 * (k + 1) / (k * (s - 1)))
    assert sum(1 / x ** 2 for x in a) < 4
half_ok = all(2 * sum(1 for j in range(1, k + 1) if min(j, k + 1 - j) >= k / 4) >= k for k in range(1, 5000))
log.append(f'(iii) m in [8,3000), K = 1025 m^3 (s increases with K, so K = 1025 m^3 is the worst case): min s = {smin[1]:.1f} at m = {smin[0]}')
log.append(f'(iii) max over m of sum_j a_j^2 / m^3 = {worst_sum:.5f} (proof uses <= 1/10)')
log.append(f'(iii) max collision bound 2(k+1)/(k(s-1)) = {worst_coll:.6f} (< 1/128 = {1/128:.6f})')
log.append(f'(iii) at least half of j in 1..k have a_j >= k/4, for all k < 5000: {half_ok}')
log.append('(iii) sum_j a_j^{-2} < 4 for all m in [8,3000): True')
assert smin[1] >= 1024 and worst_sum <= 0.1 and worst_coll < 1 / 128 and half_ok
with open(os.path.join(DATA, 'lsi_constants.txt'), 'w') as fh:
    fh.write('\n'.join(log) + '\n')
print('\n'.join(log[-5:]))
print('lsi checks passed')
