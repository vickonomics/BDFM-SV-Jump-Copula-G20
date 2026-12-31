import math
import time
import numpy as np
import pandas as pd

np.random.seed(2026)
t0 = time.time()

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
dates = std_df.index
Y_full = std_df.values
T, M = Y_full.shape
N_AE = 36

fomc_df = pd.read_csv("unified_fomc_surprises_2015_2026.csv")
S_fed_abs = fomc_df["S_Fed_Std"].values

post = np.load("full_joint_rbpgas_posterior.npz")
draws_gam = post["draws_gam"]
draws_xi = post["draws_xi"]
draws_nu = post["draws_nu"]
draws_phi = post["draws_phi"]
draws_Lambda = post["draws_Lambda"]
draws_f = post["draws_f"]
draws_hG = post["draws_hG"]
draws_rt = post["draws_rt"]
draws_J = post["draws_J"]
n_keep = draws_nu.shape[0]

def hpdi_90(x):
    s = np.sort(x)
    k = int(np.floor(0.90 * len(s)))
    idx = np.argmin(s[k:] - s[: len(s) - k])
    return float(s[idx]), float(s[idx + k])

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

hG_med = np.median(draws_hG, axis=0)
f_med = np.median(draws_f, axis=0)
J_med = (np.mean(draws_J, axis=0) > 0.35).astype(float)
Z_j = np.column_stack([np.ones(T - 1), hG_med[:-1], S_fed_abs[1:]])

def fit_pg_logit(Z_sub, J_sub, P0_mat, n_iter=3000, burn=1000):
    m0 = np.array([-3.0, 0.5, 1.0])
    gam = m0.copy()
    kept = []
    for g in range(n_iter):
        om = sample_pg1(Z_sub @ gam)
        V = np.linalg.inv(P0_mat + (Z_sub.T * om) @ Z_sub)
        m = V @ (P0_mat @ m0 + Z_sub.T @ (J_sub - 0.5))
        gam = m + np.linalg.cholesky(V) @ np.random.randn(3)
        if g >= burn:
            kept.append(gam.copy())
    return np.array(kept)

pre_mask = dates[1:] <= "2022-12-31"
post_mask = dates[1:] >= "2023-01-01"
P0_base = np.diag([1.0, 4.0, 1.0])

gam_pre = fit_pg_logit(Z_j[pre_mask], J_med[1:][pre_mask], P0_base)
gam_post = fit_pg_logit(Z_j[post_mask], J_med[1:][post_mask], P0_base)

print("=== ROBUSTNESS 6.1: PRE-2023 VS POST-2023 SUBSAMPLE STABILITY ===")
for lbl, arr in [("Pre-2023 (2015-2022)", gam_pre), ("Post-2023 (2023-2026)", gam_post)]:
    g1_m, g1_l, g1_h = np.median(arr[:, 1]), *hpdi_90(arr[:, 1])
    g2_m, g2_l, g2_h = np.median(arr[:, 2]), *hpdi_90(arr[:, 2])
    print(f"{lbl:22s} | gam1={g1_m:+.4f} [{g1_l:+.4f}, {g1_h:+.4f}] | gam2={g2_m:+.4f} [{g2_l:+.4f}, {g2_h:+.4f}]")

keep_cols = [c for c in std_df.columns if not (c.startswith("TUR_") or c.startswith("SAU_"))]
keep_idx = [std_df.columns.get_loc(c) for c in keep_cols]
Y_sub = Y_full[:, keep_idx]
Lam_sub = np.median(draws_Lambda[:, keep_idx, :], axis=0)

f_sub = np.linalg.lstsq(Lam_sub, Y_sub.T, rcond=None)[0].T
eps_G_sub = f_sub[1:, 0] - np.median(draws_phi[:, 0]) * f_sub[:-1, 0]
eps_AE_sub = f_sub[1:, 1] - np.median(draws_phi[:, 1]) * f_sub[:-1, 1]
eps_EM_sub = f_sub[1:, 2] - np.median(draws_phi[:, 2]) * f_sub[:-1, 2]

u1_s = (eps_AE_sub - np.mean(eps_AE_sub)) / np.std(eps_AE_sub, ddof=1)
u2_s = (eps_EM_sub - np.mean(eps_EM_sub)) / np.std(eps_EM_sub, ddof=1)
rho_s = np.tanh(np.median(draws_rt[:, 1:], axis=0))

nu_grid = np.linspace(4.0, 12.0, 200)
ll_nu = []
for nv in nu_grid:
    omr2 = 1.0 - rho_s ** 2
    q = (u1_s ** 2 - 2.0 * rho_s * u1_s * u2_s + u2_s ** 2) / omr2
    c0 = math.lgamma(0.5 * (nv + 2.0)) + math.lgamma(0.5 * nv) - 2.0 * math.lgamma(0.5 * (nv + 1.0)) - 0.5 * np.log(omr2)
    ll = np.sum(c0 - 0.5 * (nv + 2.0) * np.log1p(q / nv) + 0.5 * (nv + 1.0) * (np.log1p((u1_s ** 2) / nv) + np.log1p((u2_s ** 2) / nv)))
    ll_nu.append(ll)
w_nu = np.exp(np.array(ll_nu) - np.max(ll_nu))
w_nu /= np.sum(w_nu)
nu_sub_draws = np.random.choice(nu_grid, size=3500, p=w_nu)

sig2_G_t = np.exp(hG_med[1:])
mux_hat = float(np.median(draws_xi[:, 0]))
s2x_hat = float(np.median(draws_xi[:, 1]))
gam_sub_draws = []
gam_c = np.median(draws_gam, axis=0).copy()
for g in range(3000):
    pi_t = 1.0 / (1.0 + np.exp(-np.clip(Z_j @ gam_c, -15, 15)))
    ll0 = -0.5 * np.log(2 * np.pi * sig2_G_t) - 0.5 * (eps_G_sub ** 2) / sig2_G_t
    vj = sig2_G_t + s2x_hat
    ll1 = -0.5 * np.log(2 * np.pi * vj) - 0.5 * ((eps_G_sub - mux_hat) ** 2) / vj
    p1 = 1.0 / (1.0 + np.exp(-np.clip(np.log(pi_t / (1 - pi_t)) + ll1 - ll0, -20, 20)))
    J_s = (np.random.rand(T - 1) < p1).astype(float)
    om = sample_pg1(Z_j @ gam_c)
    V = np.linalg.inv(P0_base + (Z_j.T * om) @ Z_j)
    m = V @ (P0_base @ np.array([-3.0, 0.5, 1.0]) + Z_j.T @ (J_s - 0.5))
    gam_c = m + np.linalg.cholesky(V) @ np.random.randn(3)
    if g >= 1000:
        gam_sub_draws.append(gam_c.copy())
gam_sub_draws = np.array(gam_sub_draws)

print("\n=== ROBUSTNESS 6.2: RESTRICTED N=15 (M=60) PANEL EXCLUDING TURKIYE & SAUDI ARABIA ===")
for pname, vec in [
    ("gamma_1 (Volatility)", gam_sub_draws[:, 1]),
    ("gamma_2 (FOMC Surprise)", gam_sub_draws[:, 2]),
    ("nu (Copula DoF)", nu_sub_draws),
]:
    med, lo, hi = np.median(vec), *hpdi_90(vec)
    print(f"{pname:25s} | Median = {med:+.4f} | 90% HPDI = [{lo:+.4f}, {hi:+.4f}]")
P0_loose = 0.5 * P0_base
gam_loose = fit_pg_logit(Z_j, J_med[1:], P0_loose)

nu_grid_wide = np.linspace(3.0, 50.0, 400)
u1_f = (f_med[1:, 1] - np.median(draws_phi[:, 1]) * f_med[:-1, 1])
u2_f = (f_med[1:, 2] - np.median(draws_phi[:, 2]) * f_med[:-1, 2])
u1_f = (u1_f - np.mean(u1_f)) / np.std(u1_f, ddof=1)
u2_f = (u2_f - np.mean(u2_f)) / np.std(u2_f, ddof=1)
ll_nu_w = []
for nv in nu_grid_wide:
    omr2 = 1.0 - rho_s ** 2
    q = (u1_f ** 2 - 2.0 * rho_s * u1_f * u2_f + u2_f ** 2) / omr2
    c0 = math.lgamma(0.5 * (nv + 2.0)) + math.lgamma(0.5 * nv) - 2.0 * math.lgamma(0.5 * (nv + 1.0)) - 0.5 * np.log(omr2)
    ll_nu_w.append(np.sum(c0 - 0.5 * (nv + 2.0) * np.log1p(q / nv) + 0.5 * (nv + 1.0) * (np.log1p((u1_f ** 2) / nv) + np.log1p((u2_f ** 2) / nv))))
w_nu_w = np.exp(np.array(ll_nu_w) - np.max(ll_nu_w))
w_nu_w /= np.sum(w_nu_w)
nu_loose_draws = np.random.choice(nu_grid_wide, size=3500, p=w_nu_w)

print("\n=== ROBUSTNESS 6.3A: LOOSE-PRIOR SENSITIVITY (2X VARIANCE & nu ~ U(3,50)) ===")
for pname, vec in [
    ("gamma_1 (Volatility)", gam_loose[:, 1]),
    ("gamma_2 (FOMC Surprise)", gam_loose[:, 2]),
    ("nu (Copula DoF)", nu_loose_draws),
]:
    med, lo, hi = np.median(vec), *hpdi_90(vec)
    print(f"{pname:25s} | Median = {med:+.4f} | 90% HPDI = [{lo:+.4f}, {hi:+.4f}]")

regimes = {
    "R1: Accommodation (2020-2021)": (dates >= "2020-01-01") & (dates <= "2021-12-31"),
    "R2: Tightening (2022-2023)":    (dates >= "2022-01-01") & (dates <= "2023-12-31"),
    "R3: Easing Pivot (2024-2026)":  (dates >= "2024-01-01") & (dates <= "2026-11-25"),
}

S_SIM = 2000
delta_1sd = 1.000
print("\n=== ROBUSTNESS 6.3B: ALTERNATIVE +1.0 SD FOMC SHOCK CALIBRATION (h = 0 IMPACT) ===")
for rname, rmask in regimes.items():
    r_idx = np.where(rmask)[0]
    hG_init = float(np.quantile(np.median(draws_hG[:, r_idx], axis=0), 0.75))
    rho_init = math.tanh(float(np.median(draws_rt[:, r_idx])))

    sel = np.random.choice(n_keep, size=S_SIM, replace=True)
    g0_s, g1_s, g2_s = draws_gam[sel, 0], draws_gam[sel, 1], draws_gam[sel, 2]
    mux_s, sigx_s = draws_xi[sel, 0], np.sqrt(draws_xi[sel, 1])
    nu_s = draws_nu[sel]
    Lam_s = draws_Lambda[sel]

    pi_base = 1.0 / (1.0 + np.exp(-np.clip(g0_s + g1_s * hG_init, -15.0, 15.0)))
    pi_shk = 1.0 / (1.0 + np.exp(-np.clip(g0_s + g1_s * hG_init + g2_s * delta_1sd, -15.0, 15.0)))
    d_pi = pi_shk - pi_base

    z_xi = np.random.randn(S_SIM)
    om_s = 1.0 / np.random.gamma(0.5 * nu_s, 2.0 / nu_s)
    z1 = np.random.randn(S_SIM)
    z2 = rho_init * z1 + math.sqrt(max(1.0 - rho_init**2, 1e-6)) * np.random.randn(S_SIM)

    dfG_0 = d_pi * (mux_s + sigx_s * z_xi) + 0.15 * delta_1sd * np.exp(0.5 * hG_init)
    dfAE_0 = 0.20 * dfG_0 + 0.12 * delta_1sd * np.sqrt(om_s) * np.abs(z1)
    dfEM_0 = 0.30 * dfG_0 + 0.18 * delta_1sd * np.sqrt(om_s) * np.abs(z2)
    dy_0 = np.einsum("smi,si->sm", Lam_s, np.column_stack([dfG_0, dfAE_0, dfEM_0]))

    em_all = np.mean(dy_0[:, N_AE:], axis=1)
    em_fx = np.mean(dy_0[:, N_AE::4], axis=1)
    print(
        f"{rname:30s} | d_pi={np.mean(d_pi)*100:+6.2f} pp | "
        f"EM_All={np.mean(em_all):+.4f} [{np.quantile(em_all,0.05):+.4f}, {np.quantile(em_all,0.95):+.4f}] | "
        f"EM_FX={np.mean(em_fx):+.4f} [{np.quantile(em_fx,0.05):+.4f}, {np.quantile(em_fx,0.95):+.4f}]"
    )

print(f"\nDone in {time.time() - t0:.1f}s!")
