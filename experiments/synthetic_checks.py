"""Numerical checks S1-S8 of docs/RESEARCH.md (CPU, a few minutes).
usage: python experiments/synthetic_checks.py [--quick]"""
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qcalib import (damped_error_anisotropic, damped_profile_haar, dither_quantizer,  # noqa: E402
                    feedback_matrix, gptq, haar_orthogonal, oracle_profile, pivots,
                    predicted_error, round_quantizer)

QUICK = "--quick" in sys.argv
R = 4 if QUICK else 1


def s1():
    print("== S1  Lemma 1 (error identity) with dithered and deterministic GPTQ")
    rng = np.random.default_rng(0)
    d, m, step = 12, 20000 // R, 0.7
    M = rng.standard_normal((d, 30)); A = M @ M.T / 30 + 0.05 * np.eye(d)
    M2 = rng.standard_normal((d, 40)); B = M2 @ M2.T / 40
    W = rng.standard_normal((m, d)) * 3
    for name, q in [("dither", dither_quantizer(step, rng)), ("round", round_quantizer(step))]:
        E = gptq(W, A, q) - W
        emp = np.mean(np.einsum("ri,ij,rj->r", E, B, E))
        print(f"   {name:6s}: empirical/predicted = {emp / (step ** 2 / 12 * predicted_error(A, B).sum()):.4f}")


def s2():
    print("== S2  Theorem 1 (exact finite-sample law, Gaussian, undamped)")
    rng = np.random.default_rng(1)
    d, n, reps = 20, 40, 20000 // R
    M = rng.standard_normal((d, d)) * np.linspace(0.2, 2, d); Sig = M @ M.T / d + 0.1 * np.eye(d)
    L = np.linalg.cholesky(Sig); D = pivots(Sig); p = d - 1 - np.arange(d)
    te = tr = 0.0
    for _ in range(reps):
        X = rng.standard_normal((n, d)) @ L.T; H = X.T @ X / n
        te += predicted_error(H, Sig).sum(); tr += pivots(H).sum()
    print(f"   test MC/theory = {te / reps / np.sum(D * (n - 1) / (n - 1 - p)):.5f}; "
          f"in-sample MC/theory = {tr / reps / np.sum(D * (n - p) / n):.5f}")
    te = 0.0
    for _ in range(reps // 4):
        X = rng.standard_normal((n, d)); te += predicted_error(X.T @ X / n, np.eye(d)).sum()
    print(f"   isotropic GPTQ/RTN: MC {te / (reps // 4) / d:.4f}, theory {np.mean((n - 1) / (n - 1 - p)):.4f}")


def s3():
    print("== S3  Theorem 3 (free-probability pivot profile, Haar rotation)")
    rng = np.random.default_rng(2)
    d = 800
    lam = np.arange(1, d + 1) ** -1.0; lam /= lam.mean()
    O = haar_orthogonal(d, rng); Sig = (O * lam) @ O.T
    D = pivots(Sig); alphas = (d - np.arange(d)) / d
    th = oracle_profile(alphas[::50], lam)
    sim = [D[i:i + 10].mean() for i in range(0, d, 50)]
    print(f"   max |profile sim - theory| = {np.max(np.abs(np.array(sim) - th)):.4f}")
    grid = np.linspace(0, 1, 2001)[1:]; prof = oracle_profile(grid, lam)
    print(f"   oracle mean: sim {D.mean():.4f} theory {prof.mean():.4f}")
    c = 0.5; n = int(d / c)
    X = rng.standard_normal((n, d)) * np.sqrt(lam) @ O.T; H = X.T @ X / n
    print(f"   c=0.5 in-sample: sim {pivots(H).mean():.4f} theory {np.mean(prof * (1 - c * grid)):.4f}; "
          f"test: sim {predicted_error(H, Sig).mean():.4f} theory {np.mean(prof / (1 - c * grid)):.4f}")


def s4():
    print("== S4  Theorem 4(e), Haar damped profile (incl. n < d)")
    rng = np.random.default_rng(3)
    d = 600
    lam = np.arange(1, d + 1) ** -1.0; lam /= lam.mean()
    O = haar_orthogonal(d, rng); Sig = (O * lam) @ O.T
    grid = np.linspace(0, 1, 101 if QUICK else 201)[1:]
    for c in [0.5, 2.0]:
        n = int(d / c)
        X = rng.standard_normal((n, d)) * np.sqrt(lam) @ O.T; H = X.T @ X / n
        for delta in [0.003, 0.03, 0.3]:
            sim = predicted_error(H + delta * np.eye(d), Sig).mean()
            th = np.mean([damped_profile_haar(a, c, delta, lam)[0] for a in grid])
            print(f"   c={c} delta={delta}: test sim {sim:.4f} theory {th:.4f} ({100 * (th / sim - 1):+.1f}%)")


def structured_sigma(d, rng):
    sc = np.exp(rng.standard_normal(d) * 0.8); sc[:5] *= 8
    M = rng.standard_normal((d, 60)); Cc = M @ M.T / 60 + 0.2 * np.eye(d)
    Cc /= np.sqrt(np.outer(np.diag(Cc), np.diag(Cc)))
    return Cc * np.outer(sc, sc)


def s5():
    print("== S5  Theorem 4(e), anisotropic (non-Haar) ridge deterministic equivalent")
    rng = np.random.default_rng(4)
    d = 200; Sig = structured_sigma(d, rng); L = np.linalg.cholesky(Sig); md = np.mean(np.diag(Sig))
    for n in [150, 400, 2000]:
        for rel in [1e-2, 1e-1]:
            th = damped_error_anisotropic(Sig, n, rel * md).sum()
            sims = [predicted_error((lambda X: X.T @ X / n)(rng.standard_normal((n, d)) @ L.T) + rel * md * np.eye(d), Sig).sum()
                    for _ in range(20 // R)]
            print(f"   n={n} rel={rel}: sim {np.mean(sims):.1f} theory {th:.1f} ({100 * (th / np.mean(sims) - 1):+.1f}%)")


def s6():
    print("== S6  Theorem 4(d): delta* ~ theta*/n")
    rng = np.random.default_rng(4)
    d = 200; Sig = structured_sigma(d, rng); md = np.mean(np.diag(Sig))
    num = den = 0.0
    for t in range(d - 1):
        F = slice(t + 1, d); SF = Sig[F, F]; b = np.linalg.solve(SF, Sig[F, t]); Dt = Sig[t, t] - Sig[F, t] @ b
        Si = np.linalg.inv(SF); num += Dt * np.trace(Si); den += b @ Si @ b
    theta = num / den
    for n in ([4000, 16000] if QUICK else [1000, 4000, 16000, 64000]):
        f = lambda ld: damped_error_anisotropic(Sig, n, np.exp(ld)).sum()
        r = minimize_scalar(f, bounds=(np.log(1e-6 * md), np.log(10 * md)), method="bounded", options={"xatol": 1e-3})
        f0 = damped_error_anisotropic(Sig, n, 1e-9 * md).sum()
        print(f"   n={n}: delta*/(theta*/n) = {np.exp(r.x) / (theta / n):.3f}; damping gain {f0 - r.fun:.4f}; "
              f"calibration cost {f0 - pivots(Sig).sum():.3f}")


def build_from_cholesky(Dp, betas):
    d = len(Dp); S = np.zeros((d, d)); S[d - 1, d - 1] = Dp[d - 1]
    for t in range(d - 2, -1, -1):
        F = slice(t + 1, d); b = betas[t]
        S[t, F] = S[F, F] @ b; S[F, t] = S[t, F]; S[t, t] = Dp[t] + b @ S[F, F] @ b
    return S


def s7():
    print("== S7  Theorem 2: undamped GPTQ is an equalizer at the minimax value; damping blows up")
    rng = np.random.default_rng(7)
    d, n = 12, 40
    Dp = rng.uniform(0.5, 2, d); p = d - 1 - np.arange(d)
    betas = [rng.standard_normal(d - 1 - t) * 0.3 for t in range(d)]
    print(f"   minimax value = {np.sum(Dp * (n - 1) / (n - 1 - p)):.3f}")
    for scale in [1, 10, 100]:
        b2 = [b.copy() for b in betas]; b2[2] = b2[2] * scale
        S = build_from_cholesky(Dp, b2); L = np.linalg.cholesky(S)
        res = {}
        for dl in [0.0, 0.01, 0.1]:
            v = []
            for _ in range(3000 // R):
                X = rng.standard_normal((n, d)) @ L.T; H = X.T @ X / n
                v.append(predicted_error(H + dl * np.mean(np.diag(H)) * np.eye(d), S).sum())
            res[dl] = np.mean(v)
        print(f"   beta_3 x{scale:3d}: undamped {res[0.0]:.3f}  rel 1% {res[0.01]:.3f}  rel 10% {res[0.1]:.3f}")


def stein_rows(H, n, mult=1.0):
    C = feedback_matrix(H); d = H.shape[0]
    R2 = 1 - pivots(H) / np.diag(H); p = d - 1 - np.arange(d)
    for t in range(d):
        if p[t] >= 3:
            c = mult * (p[t] - 2) / (n - p[t] + 3)
            C[t, t + 1:] *= max(0.0, 1 - c * (1 - R2[t]) / max(R2[t], 1e-300))
    return C


def s8():
    print("== S8  Stein-GPTQ vs undamped GPTQ (population error, Monte Carlo)")
    rng = np.random.default_rng(8)
    d = 30
    cases = {"isotropic": np.eye(d)}
    M = rng.standard_normal((d, d)); cases["wishart-like"] = M @ M.T / d + 0.05 * np.eye(d)
    M = rng.standard_normal((d, 3)); cases["low-rank+noise"] = M @ M.T + 0.1 * np.eye(d)
    cases["AR(0.9)"] = 0.9 ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))
    cases["weak corr"] = 0.9 * np.eye(d) + 0.3 * np.ones((d, d)) / d
    risk = lambda C, S: np.einsum("ti,ij,tj->", C, S, C)
    wins = 0
    for n in [36, 45, 90, 300]:
        for name, S in cases.items():
            L = np.linalg.cholesky(S); r0 = []; r1 = []
            for _ in range(1500 // R):
                X = rng.standard_normal((n, d)) @ L.T; H = X.T @ X / n
                r0.append(risk(feedback_matrix(H), S)); r1.append(risk(stein_rows(H, n), S))
            r0, r1 = np.array(r0), np.array(r1)
            z = (r1 - r0).mean() / (r1 - r0).std() * np.sqrt(len(r0))
            wins += z < 0
            print(f"   n={n:3d} {name:15s} GPTQ {r0.mean():8.3f}  Stein {r1.mean():8.3f}  ({z:+.1f} s.e.)  "
                  f"oracle {pivots(S).sum():.3f}  RTN {np.trace(S):.3f}")
    print(f"   Stein better in {wins}/20 settings")


if __name__ == "__main__":
    for f in [s1, s2, s3, s4, s5, s6, s7, s8]:
        f()
