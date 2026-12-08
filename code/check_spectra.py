"""Spectral checks (Theorem 1.1, Lemma 2.2, Proposition 2.3, Lemma 5.1, Proposition 6.1).

Dense part (C(K,m) <= 3500): t_rel(K,m), the two bounds of Theorem 1.1, monotonicity in K,
the smallest eigenvalue of P against m/(2K), the spectrum of Q with multiplicities,
the form inequality (I-P) >= a_m (I-Q), and the trace bound of Section 6.
Lanczos part: t_rel for larger K (m = 3, 4, 5) from matrix-free products, and the
Taylor-free Fourier quotient pi(|F|^2) / (q E[1 - cos(2 pi D/K)]) of Proposition 4.1.
Open problem 5: norm of the component of PF orthogonal to F, relative to ||F||.
Output: data/spectra.csv, data/spectra_lanczos.csv; the Open problem 5 numbers are printed.
"""
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain import P_matrix, Q_matrix, P_sparse, a_m, lower_bound, upper_bound  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


def fourier_quotient(K, m):
    """pi(|F|^2) / E_P(F) with E_P(F) = q E[1 - cos(2 pi D/K)], P(D > s) = C(K-1-s, m) / C(K-1, m)."""
    C = math.comb(K - 1, m)
    e = sum((math.comb(K - d, m) - math.comb(K - 1 - d, m)) / C * (1 - math.cos(2 * math.pi * d / K))
            for d in range(1, K - m + 1))
    return (m * (K - m) / (K - 1)) / ((K - m) / K * e)


def dense():
    rows = []
    for m in range(1, 8):
        prev = None
        for K in range(m + 1, 16):
            n = math.comb(K, m)
            if n > 3500:
                break
            S, idx, P = P_matrix(K, m)
            assert np.allclose(P, P.T) and np.allclose(P.sum(1), 1)
            ev = np.linalg.eigvalsh(P)
            trel = 1.0 / (1.0 - ev[-2])
            lo, hi = lower_bound(K, m), upper_bound(m)
            _, _, Q = Q_matrix(K, m)
            evq = np.sort(np.linalg.eigvalsh(Q))
            r = min(m, K - m)
            pred = []
            for j in range(r + 1):
                mult = math.comb(K, j) - (math.comb(K, j - 1) if j else 0)
                pred += [1 - j * (K - j + 1) / (K * (m + 1))] * mult
            q_ok = len(pred) == n and np.allclose(np.sort(pred), evq, atol=1e-10)
            I = np.eye(n)
            form_min = np.linalg.eigvalsh((I - P) - a_m(m) * (I - Q)).min()
            # trace bound of Section 6 at a few times
            tb_ok = True
            for t in (1, 3, 10, 30):
                lhs = float(np.sum(ev[:-1] ** (2 * t)))
                rhs = sum(math.comb(K, j) * math.exp(-t * a_m(m) * j / (m + 1)) for j in range(1, r + 1))
                tb_ok &= lhs <= rhs * (1 + 1e-12) + 1e-12
            mono = '' if prev is None else ('yes' if trel <= prev * (1 + 1e-12) else 'NO')
            rows.append(dict(m=m, K=K, dim=n, trel=f'{trel:.10f}', lower=f'{lo:.10f}', upper=f'{hi:.10f}',
                             min_eig=f'{ev[0]:.6e}', m_over_2K=f'{m/(2*K):.6e}',
                             Q_spectrum_ok=q_ok, form_min_eig=f'{form_min:.2e}', trace_bound_ok=tb_ok,
                             nonincreasing_from_K_minus_1=mono))
            assert lo <= trel * (1 + 1e-12) and trel <= hi * (1 + 1e-12)
            assert ev[0] >= (m / (2 * K) if m >= 2 else 0) - 1e-10
            assert q_ok and form_min > -1e-10 and tb_ok and mono != 'NO'
            if K == m + 1:
                assert abs(trel - hi) < 1e-8 * hi
            prev = trel
            print(m, K, n, f'{trel:.6f}', f'[{lo:.4f}, {hi:.4f}]', f'min_eig={ev[0]:.4g}', flush=True)
    with open(os.path.join(OUT, 'spectra.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def lanczos_top(matvec, n, steps=150, seed=1):
    """Largest eigenvalue of a symmetric operator restricted to mean-zero vectors."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n); v -= v.mean(); v /= np.linalg.norm(v)
    V = [v]; alpha = []; beta = []
    w = matvec(v); w -= w.mean()
    for k in range(steps):
        a = float(w @ V[-1]); alpha.append(a)
        w = w - a * V[-1] - (beta[-1] * V[-2] if beta else 0)
        for u in V:  # full reorthogonalisation
            w -= (w @ u) * u
        w -= w.mean()
        b = float(np.linalg.norm(w))
        if b < 1e-12 or k == steps - 1:
            break
        beta.append(b); V.append(w / b)
        w = matvec(V[-1]); w -= w.mean()
    T = np.diag(alpha) + np.diag(beta[:len(alpha) - 1], 1) + np.diag(beta[:len(alpha) - 1], -1)
    return float(np.linalg.eigvalsh(T)[-1])


def lanczos():
    rows = []
    for m, Kmax in ((3, 40), (4, 28), (5, 22)):
        prev = None
        for K in range(m + 1, Kmax + 1):
            S, idx, r, c, v = P_sparse(K, m)
            n = len(S)
            mv = lambda x, r=r, c=c, v=v, n=n: np.bincount(r, weights=v * x[c], minlength=n)
            lam2 = lanczos_top(mv, n)
            trel = 1.0 / (1.0 - lam2)
            lo, hi = lower_bound(K, m), upper_bound(m)
            assert lo <= trel * (1 + 1e-9) <= hi * (1 + 1e-9) + 1e-9
            fq = fourier_quotient(K, m)
            assert lo <= fq * (1 + 1e-12) and fq <= trel * (1 + 1e-9)
            if prev is not None:
                assert trel <= prev * (1 + 1e-9)
            prev = trel
            rows.append(dict(m=m, K=K, dim=n, trel=f'{trel:.8f}', lower=f'{lo:.8f}', upper=f'{hi:.8f}',
                             ratio_trel_over_lower=f'{trel/lo:.4f}', fourier_quotient=f'{fq:.8f}',
                             ratio_trel_over_fourier=f'{trel/fq:.4f}'))
            print('lanczos', m, K, n, f'{trel:.6f}', flush=True)
    with open(os.path.join(OUT, 'spectra_lanczos.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def op5():
    """Open problem 5: ||PF - <PF,F>F/||F||^2|| / ||F|| for F(A) = sum_{x in A} omega^x."""
    for K, m in ((6, 4), (8, 3), (7, 2), (9, 1)):
        S, idx, P = P_matrix(K, m)
        w = np.exp(2j * np.pi / K)
        F = np.array([sum(w ** x for x in A) for A in S])
        PF = P @ F
        c = np.vdot(F, PF) / np.vdot(F, F)
        r = np.linalg.norm(PF - c * F) / np.linalg.norm(F)
        if m <= 2:
            assert r < 1e-12
        print(f'open problem 5: K={K} m={m} |PF - proj_F PF| / |F| = {r:.4f}', flush=True)


if __name__ == '__main__':
    dense()
    lanczos()
    op5()
    print('all spectral checks passed')
