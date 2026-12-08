# Programs for "The relaxation time of the Aldous-Fill particle process on the circle is Theta(m^3)"

Python 3 with NumPy (tested with Python 3.9.6, NumPy 2.0.2; `check_spectra.py` rerun with Python 3.13, NumPy 2.5.5). Run from the directory that
contains `code/` and `data/`, with two BLAS threads:

    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
    python3 code/check_identities.py   # < 1 s   -> data/identities.txt
    python3 code/check_coupling.py     # ~ 1 s   -> data/coupling.csv
    python3 code/check_spectra.py      # ~ 1 min -> data/spectra.csv, data/spectra_lanczos.csv
    python3 code/check_lsi_trial.py    # ~ 5 s   -> data/lsi_trial.csv, data/lsi_constants.txt

Every script stops with an AssertionError if a checked identity or inequality fails.
`data/*_run.log` are the console logs of the runs that produced the files in `data/`.

| script | what it checks | paper |
|---|---|---|
| chain.py | builds P, Q for (K, m) | - |
| check_identities.py | (a) identities (1); (b) formula (3), exact integers; (c) identity (4); (d) Lemma 3.2 and its equality case; (e) pi F, pi abs(F)^2, E_P(F), moments of D (exact rationals, all 1 <= m < K <= 29); (f) 2KP = sum of clique matrices + mI, exact | Lemmas 2.1, 2.2, 3.1, 3.2, Prop. 4.1, Lemma 5.1; Remarks 2.4, 3.4, 4.2, 6.2 |
| check_spectra.py | t_rel and both bounds of Thm 1.1(b), monotonicity in K, equality at K=m+1, smallest eigenvalue >= m/(2K), spectrum of Q with multiplicities, (I-P) - a_m (I-Q) >= 0, trace bound of Prop. 6.1; Lanczos for m=3 (K<=40), 4 (K<=28), 5 (K<=22), with the Fourier quotient pi(abs(F)^2)/(q E[1-cos(2 pi D/K)]); Open problem 5: norm of the part of PF orthogonal to F (printed to the log) | Thm 1.1, Remarks 2.4, 3.4, 4.2, 6.2, Open problems 4, 5 |
| check_coupling.py | exact TV distance between P^t(A,.) and the restricted-grid average, against b_K + b_N; stationary-law bound; inequality (6) | Lemma 5.4, Remark 5.5 |
| check_lsi_trial.py | identity (8) by brute force; exact evaluation of (8) at K = 1025 m^3, 8 <= m <= 200; counting constants of Section 7 for 8 <= m < 3000 | Thm 1.4, Remark 7.1 |
