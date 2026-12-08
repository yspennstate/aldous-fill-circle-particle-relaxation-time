"""Exact check of the random-restriction comparison (Lemma 5.3 and inequality (5.3)).

For a start A in the K-cycle, S uniform among N-sets containing A, the averaged law
E_S P_S^t(A,.) (pushed into the K-cycle) is compared in total variation with P_K^t(A,.);
the lemma says the distance is at most b_K + b_N, b_M = (m t + t(t-1)/2)/M, for t <= N-m.
Also checked: ||E_S pi_S - pi_K|| <= m^2/N + m^2/K and inequality (6).
Output: data/coupling.csv
"""
import csv
import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain import P_matrix, states  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'coupling.csv')
rows = []
for K, m, N in ((10, 2, 5), (12, 2, 6), (12, 3, 7), (13, 3, 8), (14, 2, 9), (11, 4, 9), (14, 3, 6)):
    S_K, idx_K, P_K = P_matrix(K, m)
    S_N, idx_N, P_N = P_matrix(N, m)
    nK, nN = len(S_K), len(S_N)
    # worst-start distance on the N-cycle
    PtN = np.eye(nN)
    dN = []
    for t in range(N - m + 1):
        dN.append(0.5 * np.abs(PtN - 1.0 / nN).sum(1).max())
        PtN = PtN @ P_N
    for A in (S_K[0], S_K[len(S_K) // 3]):
        e = np.zeros(nK); e[idx_K[A]] = 1
        rest = [x for x in range(K) if x not in A]
        Ss = [tuple(sorted(set(A) | set(T))) for T in itertools.combinations(rest, N - m)]
        piS = np.zeros(nK)
        for Sset in Ss:
            for B in S_N:
                piS[idx_K[tuple(Sset[i] for i in B)]] += 1.0 / (len(Ss) * nN)
        pi_err = 0.5 * np.abs(piS - 1.0 / nK).sum()
        assert pi_err <= m * m / N + m * m / K + 1e-12
        for t in range(1, N - m + 1):
            full = e @ np.linalg.matrix_power(P_K, t)
            avg = np.zeros(nK)
            for Sset in Ss:
                start = np.zeros(nN); start[idx_N[tuple(Sset.index(a) for a in A)]] = 1
                law = start @ np.linalg.matrix_power(P_N, t)
                for B, p in zip(S_N, law):
                    avg[idx_K[tuple(Sset[i] for i in B)]] += p / len(Ss)
            tv = 0.5 * np.abs(full - avg).sum()
            bK = (m * t + t * (t - 1) / 2) / K
            bN = (m * t + t * (t - 1) / 2) / N
            dK_A = 0.5 * np.abs(full - 1.0 / nK).sum()
            rhs = dN[t] + 2 * (bN + m * m / N)
            assert tv <= bK + bN + 1e-12 and dK_A <= rhs + 1e-12
            rows.append(dict(K=K, m=m, N=N, A=' '.join(map(str, A)), t=t, tv_full_vs_avg=f'{tv:.6f}',
                             bK_plus_bN=f'{bK+bN:.6f}', pi_err=f'{pi_err:.6f}', pi_bound=f'{m*m/N+m*m/K:.6f}',
                             d_K_from_A=f'{dK_A:.6f}', rhs_ineq6=f'{rhs:.6f}'))
            print(K, m, N, A, t, f'{tv:.5f} <= {bK+bN:.5f}', flush=True)
with open(OUT, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print('coupling checks passed')
