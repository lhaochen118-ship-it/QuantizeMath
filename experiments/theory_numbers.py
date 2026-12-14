"""Numbers quoted in docs/RESEARCH.md that follow from the closed forms (CPU, seconds).
usage: python experiments/theory_numbers.py [ACT_DIR]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qcalib import oracle_profile  # noqa: E402

print("== Isotropic inputs: E[undamped GPTQ]/RTN = (1/c) log(1/(1-c)) (Cor. 1.2)")
for c in [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
    print(f"  c=d/n={c:5.2f}: {np.log(1 / (1 - c)) / c:.3f}")

print("== Break-even sample size (Cor. 1.3, sufficient): n > (d G - 1)/(G - 1), G = RTN/oracle")
for G in [1.25, 1.5, 2, 4, 10]:
    print(f"  G={G:5.2f}: n/d > {(G) / (G - 1):.2f}")

grid = np.linspace(0, 1, 4001)[1:]


def profile_numbers(lam, label, cs=(0.1, 0.25, 0.5, 0.75)):
    lam = lam / lam.mean()
    D = oracle_profile(grid, lam)
    gm = np.exp(np.mean(np.log(lam)))
    orc = D.mean()
    print(f"== {label}: RTN=1, oracle GPTQ after Haar rotation={orc:.4f} (gain {1 / orc:.2f}x, "
          f"{0.5 * np.log2(1 / orc):.2f} bit), det-bound GM={gm:.4f}, price of random rotation={orc / gm:.4f}")
    for c in cs:
        tr = np.mean(D * (1 - c * grid))
        te = np.mean(D / (1 - c * grid))
        print(f"   c={c:4.2f}: in-sample={tr:.4f}  test={te:.4f}  test/in-sample={te / tr:.3f}  test/oracle={te / orc:.3f}")


d = 4096
profile_numbers(np.arange(1, d + 1) ** -1.0, "power law i^-1")
profile_numbers(np.arange(1, d + 1) ** -0.5, "power law i^-0.5")
rng = np.random.default_rng(0)
Z = rng.standard_normal((d, 2 * d))
profile_numbers(np.linalg.eigvalsh(Z @ Z.T / (2 * d)), "Marchenko-Pastur ratio 1/2")

if len(sys.argv) > 1:
    act = sys.argv[1]
    for L in [4, 12, 20]:
        X = np.load(os.path.join(act, f"granite_L{L}_attn_cal.npy")).astype(np.float64)
        lam = np.clip(np.linalg.eigvalsh(X.T @ X / X.shape[0]), 1e-12, None)
        profile_numbers(lam, f"Granite L{L} attention input (pool covariance, d=1024)")
        T = np.load(os.path.join(act, f"granite_L{L}_topk_cal.npy")).astype(np.int64)
        pi = np.bincount(T.flatten(), minlength=32) / T.size
        E = len(pi)
        print(f"   routing freq: max {pi.max():.3f} min {pi.min():.4f}; sqrt-law gain over natural/balanced "
              f"(first order, equal K_e) = E/(sum sqrt pi)^2 = {E / np.sum(np.sqrt(pi)) ** 2:.3f}")
