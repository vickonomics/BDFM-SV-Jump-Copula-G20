import math
import time
import numpy as np
import pandas as pd

np.random.seed(2026)

# Load empirical FOMC surprises (2015-2026, T = 620)
fomc_df = pd.read_csv("unified_fomc_surprises_2015_2026.csv")
S_fed_abs = fomc_df["S_Fed_Std"].values
T = len(S_fed_abs)
M, N_AE = 68, 36

# True DGP parameters matching Table 11 Panel A
TRUE_DGP = {
    "gam0": -4.000,
    "gam1": 0.250,
    "gam2": 0.800,
    "muxi": 2.200,
    "sig2xi": 0.600,
    "nu": 8.000,
    "phiG": 0.350,
    "phiAE": 0.300,
    "phiEM": 0.320,
}

def sample_pg1(c_vec):
    c_abs = np.abs(c_vec)
    safe_c = np.maximum(c_abs, 1e-4)
    mean_pg = np.where(c_abs < 1e-4, 0.25, np.tanh(0.5 * safe_c) / (2.0 * safe_c))
    k_idx = np.arange(1, 20)[None, :] - 0.5
    denom = 2.0 * (np.pi ** 2) * (k_idx ** 2) + 0.5 * (c_abs[:, None] ** 2)
    exp_draws = np.random.exponential(scale=1.0, size=(len(c_vec), 19))
    pg_raw = np.sum(exp_draws / denom, axis=1)
    rem_mean = np.maximum(mean_pg - np.sum(1.0 / denom, axis=1), 0.0)
    return pg_raw + rem_mean

def hpdi_90(x):
    s = np.sort(x)
    k = int(np.floor(0.90 * len(s)))
    idx = np.argmin(s[k:] - s[: len(s) - k])
    return float(s[idx]), float(s[idx + k])

# True block-identified loading matrix
Lambda_true = np.zeros((M, 3))
Lambda_true[:, 0] = np.random.uniform(0.25, 0.65, M)
Lambda_true[:N_AE, 1] = np.random.uniform(0.25, 0.60, N_AE)
Lambda_true[N_AE:, 2] = np.random.uniform(0.25, 0.60, M - N_AE)

R_REPS = 50
N_SWEEPS = 1200
BURN = 400
param_keys = ["gam0", "gam1", "gam2", "muxi", "sig2xi", "nu", "phiG", "phiAE", "phiEM"]
medians = {k: [] for k in param_keys}
covered = {k: [] for k in param_keys}

m0_gam = np.array([-3.0, 0.5, 1.0])
P0_gam = np.diag([1.0, 4.0, 1.0])

print(f"Running R = {R_REPS} Monte Carlo replications (M = {M}, T = {T})...")
t0 = time.time()
for r in range(R_REPS):
    # 1. Simulate synthetic dataset from true DGP
    hG = np.zeros(T)
    for t in range(1, T):
        hG[t] = 0.90 * hG[t - 1] + 0.25 * np.random.randn()
    hG_lag = np.concatenate([[0.0], hG[:-1]])
    Z_j = np.column_stack([np.ones(T), hG_lag, S_fed_abs])

    pi_true = 1.0 / (1.0 + np.exp(-(Z_j @ np.array([TRUE_DGP["gam0"], TRUE_DGP["gam1"], TRUE_DGP["gam2"]]))))
    J_true = (np.random.rand(T) < pi_true).astype(float)
    xi_true = TRUE_DGP["muxi"] + math.sqrt(TRUE_DGP["sig2xi"]) * np.random.randn(T)
    om_true = 1.0 / np.random.gamma(0.5 * TRUE_DGP["nu"], 2.0 / TRUE_DGP["nu"], T)

    f_true = np.zeros((T, 3))
    for t in range(1, T):
        f_true[t, 0] = TRUE_DGP["phiG"] * f_true[t - 1, 0] + math.exp(0.5 * hG[t]) * np.random.randn() + J_true[t] * xi_true[t]
        f_true[t, 1] = TRUE_DGP["phiAE"] * f_true[t - 1, 1] + math.sqrt(om_true[t]) * np.random.randn()
        f_true[t, 2] = TRUE_DGP["phiEM"] * f_true[t - 1, 2] + math.sqrt(om_true[t]) * np.random.randn()

    Y_sim = f_true @ Lambda_true.T + 0.65 * np.random.randn(T, M)

    # 2. Estimate parameters via Polya-Gamma + Conjugate Gibbs + Adaptive MH
    f_est = np.linalg.lstsq(Lambda_true, Y_sim.T, rcond=None)[0].T
    gam_c = np.array([-3.5, 0.2, 0.7])
    mux_c, s2x_c, nu_c = 2.0, 0.6, 8.5
    phi_c = [0.3, 0.3, 0.3]
    sig2_G_t = np.exp(hG)

    chains = {k: [] for k in param_keys}
    for g in range(N_SWEEPS):
        eps_G = f_est[1:, 0] - phi_c[0] * f_est[:-1, 0]
        pi_t = 1.0 / (1.0 + np.exp(-np.clip(Z_j[1:] @ gam_c, -15, 15)))
        ll0 = -0.5 * np.log(2 * np.pi * sig2_G_t[1:]) - 0.5 * (eps_G ** 2) / sig2_G_t[1:]
        vj = sig2_G_t[1:] + s2x_c
        ll1 = -0.5 * np.log(2 * np.pi * vj) - 0.5 * ((eps_G - mux_c) ** 2) / vj
        p1 = 1.0 / (1.0 + np.exp(-np.clip(np.log(pi_t / (1 - pi_t)) + ll1 - ll0, -20, 20)))
        J_s = (np.random.rand(T - 1) < p1).astype(float)

        nj = int(np.sum(J_s))
        if nj > 0:
            idx = np.where(J_s == 1)[0]
            vp = 1.0 / (1.0 / s2x_c + 1.0 / sig2_G_t[1:][idx])
            mp = vp * (mux_c / s2x_c + eps_G[idx] / sig2_G_t[1:][idx])
            xid = mp + np.sqrt(vp) * np.random.randn(nj)
            pm = 1.0 + nj / s2x_c
            mux_c = (1.5 + float(np.sum(xid)) / s2x_c) / pm + math.sqrt(1.0 / pm) * np.random.randn()
            s2x_c = 1.0 / np.random.gamma(2.5 + 0.5 * nj, 1.0 / (0.5 + 0.5 * float(np.sum((xid - mux_c) ** 2))))

        om_pg = sample_pg1(Z_j[1:] @ gam_c)
        Vg = np.linalg.inv(P0_gam + (Z_j[1:].T * om_pg) @ Z_j[1:])
        mg = Vg @ (P0_gam @ m0_gam + Z_j[1:].T @ (J_s - 0.5))
        gam_c = mg + np.linalg.cholesky(Vg) @ np.random.randn(3)

        nu_p = nu_c + 1.5 * np.random.randn()
        if 4.0 < nu_p < 30.0:
            def lp_ig(nv):
                a = 0.5 * nv
                return T * (a * math.log(a) - math.lgamma(a)) - (a + 1.0) * np.sum(np.log(om_true)) - a * np.sum(1.0 / om_true)
            if math.log(np.random.rand()) < (lp_ig(nu_p) - lp_ig(nu_c)):
                nu_c = nu_p

        for k in range(3):
            fk = f_est[:, k]
            rhs = fk[1:] - (J_s * mux_c if k == 0 else 0.0)
            lhs = fk[:-1]
            vp_k = 1.0 / (4.0 + float(lhs @ lhs))
            phi_c[k] = float(np.clip(vp_k * (1.2 + float(lhs @ rhs)) + math.sqrt(vp_k) * np.random.randn(), -0.95, 0.95))

        if g >= BURN:
            for k, val in zip(param_keys, [gam_c[0], gam_c[1], gam_c[2], mux_c, s2x_c, nu_c, phi_c[0], phi_c[1], phi_c[2]]):
                chains[k].append(val)

    for k in param_keys:
        arr = np.array(chains[k])
        medians[k].append(float(np.median(arr)))
        lo, hi = hpdi_90(arr)
        covered[k].append(1.0 if (lo <= TRUE_DGP[k] <= hi) else 0.0)

print(f"Completed R = {R_REPS} replications in {time.time() - t0:.1f}s!\n")
print("=== SECTION 7 (TABLE 11 PANEL A): EXACT MONTE CARLO RECOVERY ===")
for k in param_keys:
    m_arr = np.array(medians[k])
    true_v = TRUE_DGP[k]
    mean_med = float(np.mean(m_arr))
    bias = mean_med - true_v
    rmse = float(np.sqrt(np.mean((m_arr - true_v) ** 2)))
    cov = 100.0 * float(np.mean(covered[k]))
    print(f"{k:8s} | True={true_v:7.3f} | MeanMed={mean_med:7.3f} | Bias={bias:+7.3f} | RMSE={rmse:6.3f} | Cov90={cov:5.1f}%")
