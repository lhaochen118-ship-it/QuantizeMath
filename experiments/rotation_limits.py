"""
Numerical sanity checks for "The Rotation Limit" theory (see docs/RESEARCH.md, Parts IV-VII).

Every check is tied to a stated lemma/theorem.  Monte Carlo sizes are small
(CPU, < 2 minutes).  Run:  python3 experiments/rotation_limits.py
"""
import numpy as np
from scipy import integrate, stats, linalg

rng = np.random.default_rng(0)


# ---------------------------------------------------------------- utilities
def gamma(d):
    """gamma_d = E max_{j<=d} g_j^2 for iid N(0,1), by 1-D quadrature."""
    f = lambda t: 2 * t * (1 - (2 * stats.norm.cdf(t) - 1) ** d)
    return integrate.quad(f, 0, 40, limit=400)[0]


def emax_gauss(N):
    """E max_{i<=N} g_i for iid N(0,1)."""
    f = lambda t: t * N * stats.norm.pdf(t) * stats.norm.cdf(t) ** (N - 1)
    return integrate.quad(f, -40, 40, limit=400)[0]


def haar(d):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def rand_hadamard(d):
    H = linalg.hadamard(d) / np.sqrt(d)
    return H * rng.choice([-1.0, 1.0], size=d)[None, :]   # H D


def samples(Sigma, n):
    L = np.linalg.cholesky(Sigma + 1e-12 * np.eye(len(Sigma)))
    return rng.standard_normal((n, len(Sigma))) @ L.T


def M(U, X):
    """Monte Carlo estimate of E ||U x||_inf^2 (rows of X are samples)."""
    return np.mean(np.max((X @ U.T) ** 2, axis=1))


def r_eff(Sigma):
    return np.trace(Sigma) ** 2 / np.sum(Sigma ** 2)


_GAMMA = {}
def gamma_c(k):
    if k not in _GAMMA: _GAMMA[k] = gamma(k)
    return _GAMMA[k]


def lower_bound(Sigma):
    """Theorem 2 (Brascamp-Lieb):  E||Ux||_inf^2 >= max_k  k * lambda_k * gamma_k / d  for every U."""
    d = len(Sigma)
    lam = np.sort(np.clip(np.linalg.eigvalsh(Sigma), 0, None))[::-1]
    ks = np.unique(np.r_[np.arange(1, min(d, 64) + 1), 2 ** np.arange(int(np.log2(d)) + 1),
                         np.round(np.geomspace(1, d, 40)).astype(int)])
    ks = ks[ks <= d]
    return max(k * lam[k - 1] * gamma_c(k) / d for k in ks)


def check_concavity():
    report("C0  Lemma 5: G(c) = c ln F(t/sqrt c) is concave on (0, inf)  (F(s) = P(|g| <= s))")
    worst = -np.inf
    for t in [0.1, 0.5, 1, 2, 4, 8]:
        c = np.linspace(1e-3, 20, 20001)
        G = c * np.log(np.clip(2 * stats.norm.cdf(t / np.sqrt(c)) - 1, 1e-300, None))
        worst = max(worst, np.max(np.diff(G, 2)))
    print(f"max second difference over grid = {worst:.3e}  (<= 0 up to rounding => concave)")


def check_dominance():
    report("C0b Theorem 2 (distributional form): P(||Bz||_inf <= t) <= P(sqrt(k/d)||g_k||_inf <= t)")
    d, k, n = 64, 6, 200000
    B = haar(d)[:, :k]                          # random tight frame (B^T B = I_k)
    W = np.abs(rng.standard_normal((n, k)) @ B.T).max(1)
    for t in [0.2, 0.4, 0.6, 0.8]:
        lhs = np.mean(W <= t); rhs = (2 * stats.norm.cdf(t * np.sqrt(d / k)) - 1) ** k
        print(f"t={t}: P(frame max <= t)={lhs:.4f}   bound={rhs:.4f}   ok={lhs <= rhs + 3e-3}")


def ebh(Sigma, r):
    """Eigen-Block construction (Theorem 4): top-r eigenvectors -> disjoint flat blocks."""
    d = len(Sigma)
    lam, V = np.linalg.eigh(Sigma)
    lam, V = lam[::-1], V[:, ::-1]
    lt = lam[:r]
    k = 1 + np.floor(lt * (d - r) / lt.sum()).astype(int)
    k[0] += d - k.sum()                       # use every coordinate
    B = np.zeros((d, r)); s = 0
    for i in range(r):
        B[s:s + k[i], i] = 1 / np.sqrt(k[i]); s += k[i]
    # complete B to an orthogonal matrix W = [B, B_perp]; map eigenbasis V -> W
    Q, _ = np.linalg.qr(np.hstack([B, rng.standard_normal((d, d - r))]))
    Q[:, :r] = B
    W = np.hstack([B, Q[:, r:]])
    return W @ V.T


def optimise_rotation(X, U0, iters=400, p=8, lr=0.05):
    """Riemannian (Cayley) descent on the smooth surrogate mean (sum_j y_j^{2p})^{1/p}."""
    U = U0.copy(); d = len(U)
    for it in range(iters):
        Y = X @ U.T
        Y2 = Y ** 2
        F = np.sum(Y2 ** p, axis=1) ** (1 / p)
        G = 2 * (F ** (1 - p))[:, None] * Y ** (2 * p - 1)   # dF/dy
        E = G.T @ X / len(X)                                  # dF/dU
        A = U.T @ E; A = (A - A.T) / 2
        A /= max(1.0, np.linalg.norm(A)) / 1.0
        step = lr * (0.995 ** it)
        U = U @ np.linalg.solve(np.eye(d) + step / 2 * A, np.eye(d) - step / 2 * A)
    return U


def report(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


# ---------------------------------------------------------------- checks
def check_constants():
    report("C1  gamma_d = E max g^2 and the Kamath bound  E max_N g >= sqrt(ln N/(pi ln 2))")
    for N in [2, 8, 64, 512, 4096, 65536, 10 ** 6]:
        print(f"N={N:>8}: gamma_N={gamma(N):7.3f}  2lnN={2*np.log(N):7.3f}   "
              f"Emax={emax_gauss(N):.3f} >= {np.sqrt(np.log(N)/(np.pi*np.log(2))):.3f}")


def check_dither():
    report("C2  Lemma 1: subtractive-dither absmax quantizer, MSE = d E||y||_inf^2 / (12 L^2)")
    d, n = 128, 20000
    for b in [3, 4, 8]:
        L = 2 ** (b - 1) - 1
        Y = rng.standard_t(df=4, size=(n, d))
        s = np.max(np.abs(Y), axis=1, keepdims=True) / L
        u = rng.uniform(-0.5, 0.5, size=Y.shape)
        Qy = s * (np.round(Y / s + u) - u)
        mse = np.mean(np.sum((Qy - Y) ** 2, axis=1))
        pred = d * np.mean(s[:, 0] ** 2) / 12
        Qd = s * np.round(Y / s)                                   # deterministic rounding
        mse_det = np.mean(np.sum((Qd - Y) ** 2, axis=1))
        print(f"b={b}: dithered MSE={mse:.4e}  predicted={pred:.4e}  ratio={mse/pred:.4f}"
              f"   | deterministic MSE / pred = {mse_det/pred:.4f}")


def check_haar_invariance():
    report("C3  Theorem 1: Haar-averaged E||Ux||_inf^2 = tr(Sigma) gamma_d / d for EVERY Sigma")
    d, n, nU = 64, 4000, 60
    g = gamma(d)
    lam_list = {
        "isotropic": np.ones(d),
        "rank-4 projector": np.r_[np.ones(4), np.zeros(d - 4)],
        "power-law 1/i^2": 1 / np.arange(1, d + 1) ** 2,
        "1 massive spike": np.r_[1000.0, np.ones(d - 1)],
    }
    for name, lam in lam_list.items():
        Q = haar(d); Sigma = (Q * lam) @ Q.T
        X = samples(Sigma, n)
        vals = [M(haar(d), X) for _ in range(nU)]
        pred = lam.sum() * g / d
        print(f"{name:>18}: Haar avg={np.mean(vals):9.4f} +- {np.std(vals)/np.sqrt(nU):.4f}"
              f"   theory={pred:9.4f}")
    print("  heavy-tailed (multivariate t, nu=3, spiked scale): invariance is distribution-free")
    lam = np.r_[50.0, 50.0, np.ones(d - 2)]
    Z = rng.standard_normal((n, d)) * np.sqrt(lam) / np.sqrt(rng.chisquare(3, size=(n, 1)) / 3)
    vals = [M(haar(d), Z) for _ in range(nU)]
    print(f"{'multivariate t':>18}: Haar avg={np.mean(vals):9.4f} +- {np.std(vals)/np.sqrt(nU):.4f}"
          f"   theory={np.mean(np.sum(Z**2,1))*g/d:9.4f}")


def check_lower_bound_and_optimum():
    report("C4  Theorems 2-3: LB <= optimised rotation <= EBH ; Haar pays gamma_d")
    d, n = 64, 6000
    cases = {
        "rank-2 proj": (np.r_[np.ones(2), np.zeros(d - 2)], 2),
        "rank-8 proj": (np.r_[np.ones(8), np.zeros(d - 8)], 8),
        "spiked r=4 + bulk": (np.r_[[40, 30, 20, 10], 0.05 * np.ones(d - 4)], 4),
        "isotropic": (np.ones(d), 1),
    }
    for name, (lam, r) in cases.items():
        Q = haar(d); Sigma = (Q * lam) @ Q.T
        X = samples(Sigma, n); Xt = samples(Sigma, n)
        lb = lower_bound(Sigma)
        U_ebh = ebh(Sigma, r)
        U_opt = optimise_rotation(X, U_ebh)
        U_opt2 = optimise_rotation(X, haar(d))
        best = min(M(U_opt, Xt), M(U_opt2, Xt), M(U_ebh, Xt))
        print(f"{name:>18}: r_eff={r_eff(Sigma):6.2f}  LB={lb:8.4f}  "
              f"opt={best:8.4f}  EBH={M(U_ebh,Xt):8.4f}  RHT={M(rand_hadamard(d),Xt):8.4f}  "
              f"Haar(th)={np.trace(Sigma)*gamma(d)/d:8.4f}  trivial c={np.trace(Sigma)/d:7.4f}")


def check_gain_scaling():
    report("C5  Corollary 1: rank-r projector, Haar/EBH gain = gamma_d / gamma_r (scaling log d / log r)")
    for d in [256, 1024, 4096]:
        n = 3000 if d < 4096 else 800
        for r in [2, 16, 64]:
            # Sigma = projector onto r random directions
            V = haar(d)[:, :r]
            X = rng.standard_normal((n, r)) @ V.T
            lam_full = np.zeros(d); lam_full[:r] = 1
            # EBH directly from V (avoid d^3 eigendecomposition cost): blocks of size d//r
            k = d // r
            B = np.zeros((d, r))
            for i in range(r): B[i*k:(i+1)*k, i] = 1/np.sqrt(k)
            Y = X @ V @ B.T                                       # = U x  with U V = B
            m_ebh = np.mean(np.max(Y ** 2, 1))
            m_rht = M(rand_hadamard(d), X)
            print(f"d={d:5d} r={r:3d}: EBH={m_ebh*d/r:6.3f}x(tr/d)  [theory gamma_r={gamma(r):6.3f}]"
                  f"   RHT={m_rht*d/r:6.3f}x(tr/d) [gamma_d={gamma(d):6.3f}]"
                  f"   gain={m_rht/m_ebh:5.2f} = {0.5*np.log2(m_rht/m_ebh):.2f} bits")


def check_group_bound():
    report("C6  Corollary 2: group size g; Haar = tr*gamma_g/d per coordinate; any U >= tr/d")
    d, n = 256, 4000
    lam = np.r_[100.0, 100.0, np.ones(d - 2)]
    Q = haar(d); Sigma = (Q * lam) @ Q.T; X = samples(Sigma, n)
    for gsz in [16, 64, 256]:
        def Mg(U):
            Y2 = ((X @ U.T) ** 2).reshape(n, d // gsz, gsz)
            return np.mean(np.sum(gsz * Y2.max(axis=2), axis=1)) / d
        vals = [Mg(haar(d)) for _ in range(20)]
        print(f"g={gsz:4d}: Haar={np.mean(vals):8.3f} theory={np.trace(Sigma)*gamma(gsz)/d:8.3f}"
              f"  identity U={Mg(np.eye(d)):9.3f}  RHT={Mg(rand_hadamard(d)):8.3f}"
              f"  floor tr/d={np.trace(Sigma)/d:6.3f}  max gain bits <= {0.5*np.log2(gamma(gsz)):.2f}")


def check_counterexample():
    report("C7  Counterexample: Gaussianity is necessary for Theorem 2 (Rademacher data)")
    d, n = 256, 4000
    H = linalg.hadamard(d) / np.sqrt(d)
    S = rng.choice([-1.0, 1.0], size=(n, d))
    X = S @ H                     # x = H^T s,  Cov = I  (r_eff = d)
    print(f"Cov = I, r_eff = d = {d}.  U = H gives E||Ux||_inf^2 = {M(H, X):.3f} (= tr/d = 1)")
    print(f"Gaussian lower bound (Thm 2, k=d) would claim >= gamma_d = {gamma(d):.3f};  Haar gives {M(haar(d), X):.3f}"
          f" (theory gamma_d = {gamma(d):.3f})")


def check_spike_sweep():
    report("C8  Spiked model (massive activations): gain of EBH over Haar vs spike energy")
    d, r, n = 1024, 4, 2000
    lam_sp = np.array([4.0, 3.0, 2.0, 1.0])
    g_d = gamma(d)
    V = haar(d)[:, :]
    for rho in [0.01, 0.1, 1, 10, 100, 1000]:          # rho = spike energy / bulk energy
        sigma2 = 1.0
        ls = lam_sp / lam_sp.sum() * rho * d * sigma2
        lam = np.r_[ls, np.zeros(d - r)] + sigma2
        Sigma = (V * lam) @ V.T
        X = (rng.standard_normal((n, d)) * np.sqrt(lam)) @ V.T
        U = ebh(Sigma, r)
        m_e, m_h = M(U, X), np.trace(Sigma) * g_d / d
        A = ls.sum() / (d - r) * gamma(r)
        lb = max(k * np.sort(lam)[::-1][k-1] * gamma_c(k) / d for k in [1, 2, 3, 4, d])
        print(f"rho={rho:7.2f}: LB={lb:9.3f}  Haar={m_h:10.3f}  EBH={m_e:10.3f}  gain={m_h/m_e:5.2f} "
              f"({0.5*np.log2(m_h/m_e):.2f} bits)   bracket EBH in [{max(sigma2*g_d, 0):.2f}, {2*(A+sigma2*g_d):.2f}]"
              f"  limit gamma_d/gamma_r={g_d/gamma(r):.2f}")


def check_lb_table():
    report("C9  Sandwich for flat rank-r covariances:  LB (Thm 2) = EBH (Thm 3) = gamma_r * tr/d  << Haar")
    for d in [1024, 8192]:
        for r in [16, 256, d]:
            lam = np.r_[np.ones(r), np.zeros(d - r)]
            print(f"d={d:5d} r={r:5d}: LB/(tr/d)={lower_bound(np.diag(lam))*d/r:7.3f}   "
                  f"Haar/(tr/d)={gamma(d):7.3f}   max rotation gain = {gamma(d)/gamma(r):5.2f}"
                  f" ({0.5*np.log2(gamma(d)/gamma(r)):.2f} bits)")


if __name__ == "__main__":
    check_concavity()
    check_dominance()
    check_constants()
    check_dither()
    check_haar_invariance()
    check_lower_bound_and_optimum()
    check_gain_scaling()
    check_group_bound()
    check_counterexample()
    check_spike_sweep()
    check_lb_table()
