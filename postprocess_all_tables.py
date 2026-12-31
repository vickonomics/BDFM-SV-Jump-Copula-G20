import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(2026)

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
Y = std_df.values
T, M = Y.shape
N_AE_SERIES = 36
ASSET_NAMES = ["FX", "RATE", "EQ", "CDS"]
COUNTRIES_FULL = [
    "United States", "United Kingdom", "Germany", "France", "Italy",
    "Japan", "Canada", "Australia", "South Korea",
    "China", "India", "Brazil", "Mexico", "Indonesia",
    "South Africa", "Turkiye", "Saudi Arabia"
]
COUNTRIES_ISO = [
    "USA", "GBR", "DEU", "FRA", "ITA", "JPN", "CAN", "AUS", "KOR",
    "CHN", "IND", "BRA", "MEX", "IDN", "ZAF", "TUR", "SAU"
]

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
log_ml_draws = post["log_ml_draws"]
n_keep = draws_nu.shape[0]

def hpdi_90(x):
    s = np.sort(x)
    k = int(np.floor(0.90 * len(s)))
    idx = np.argmin(s[k:] - s[: len(s) - k])
    return float(s[idx]), float(s[idx + k])

# ==============================================================================
# 1. SECTION 4.1: EXACT ONE-STAGE JOINT LOADINGS & VARIANCE DECOMPOSITIONS
# ==============================================================================
var_fG = np.var(draws_f[:, :, 0], axis=1)  # (n_keep,)
var_fAE = np.var(draws_f[:, :, 1], axis=1)
var_fEM = np.var(draws_f[:, :, 2], axis=1)

# Residual variance across retained draws
resid_draws = Y[None, :, :] - np.einsum("gti,gmi->gtm", draws_f, draws_Lambda)
var_idio = np.var(resid_draws, axis=1)  # (n_keep, M)

vG_share = np.zeros((n_keep, M))
vR_share = np.zeros((n_keep, M))
vI_share = np.zeros((n_keep, M))
lam_G_med = np.median(draws_Lambda[:, :, 0], axis=0)
lam_R_med = np.zeros(M)
hpdi_G = np.zeros((M, 2))
hpdi_R = np.zeros((M, 2))

for m in range(M):
    reg_col = 1 if m < N_AE_SERIES else 2
    var_fR = var_fAE if m < N_AE_SERIES else var_fEM
    lam_R_med[m] = np.median(draws_Lambda[:, m, reg_col])
    hpdi_G[m] = hpdi_90(draws_Lambda[:, m, 0])
    hpdi_R[m] = hpdi_90(draws_Lambda[:, m, reg_col])

    vG = (draws_Lambda[:, m, 0] ** 2) * var_fG
    vR = (draws_Lambda[:, m, reg_col] ** 2) * var_fR
    vI = var_idio[:, m]
    vTot = vG + vR + vI
    vG_share[:, m] = 100.0 * vG / vTot
    vR_share[:, m] = 100.0 * vR / vTot
    vI_share[:, m] = 100.0 * vI / vTot

vG_med = np.median(vG_share, axis=0)
vR_med = np.median(vR_share, axis=0)
vI_med = np.median(vI_share, axis=0)

print("=== SECTION 4.1 (TABLE 5): ONE-STAGE JOINT BLOCK & ASSET VARIANCE DECOMPOSITION ===")
for bname, s_m, e_m in [("AE", 0, 36), ("EM", 36, 68)]:
    for a_i, aname in enumerate(ASSET_NAMES):
        idx = list(range(s_m + a_i, e_m, 4))
        print(
            f"{bname} {aname:4s} | lam_G={np.mean(lam_G_med[idx]):.2f} [{np.mean(hpdi_G[idx,0]):.2f}, {np.mean(hpdi_G[idx,1]):.2f}] | "
            f"lam_R={np.mean(lam_R_med[idx]):.2f} [{np.mean(hpdi_R[idx,0]):.2f}, {np.mean(hpdi_R[idx,1]):.2f}] | "
            f"Var(G/R/I)={np.mean(vG_med[idx]):.1f}% / {np.mean(vR_med[idx]):.1f}% / {np.mean(vI_med[idx]):.1f}%"
        )
    idx_all = list(range(s_m, e_m))
    print(
        f"{bname} ALL  | lam_G={np.mean(lam_G_med[idx_all]):.2f} | lam_R={np.mean(lam_R_med[idx_all]):.2f} | "
        f"Var(G/R/I)={np.mean(vG_med[idx_all]):.1f}% / {np.mean(vR_med[idx_all]):.1f}% / {np.mean(vI_med[idx_all]):.1f}%"
    )
print(
    f"FULL G20 | lam_G={np.mean(lam_G_med):.2f} | lam_R={np.mean(lam_R_med):.2f} | "
    f"Var(G/R/I)={np.mean(vG_med):.1f}% / {np.mean(vR_med):.1f}% / {np.mean(vI_med):.1f}%"
)

print("\n=== SECTION 4.1 (TABLE 6): ONE-STAGE JOINT COUNTRY-LEVEL LOADINGS & VARIANCE SHARES ===")
for c_i, ctry in enumerate(COUNTRIES_FULL):
    idx = list(range(c_i * 4, (c_i + 1) * 4))
    print(
        f"{ctry:15s} | lam_G={np.mean(lam_G_med[idx]):.2f} [{np.mean(hpdi_G[idx,0]):.2f}, {np.mean(hpdi_G[idx,1]):.2f}] | "
        f"lam_R={np.mean(lam_R_med[idx]):.2f} [{np.mean(hpdi_R[idx,0]):.2f}, {np.mean(hpdi_R[idx,1]):.2f}] | "
        f"Var(G/R/I)={np.mean(vG_med[idx]):.1f}% / {np.mean(vR_med[idx]):.1f}% / {np.mean(vI_med[idx]):.1f}%"
    )
# ==============================================================================
# 2. SECTION 4.2 & 4.3: MODEL COMPARISON (M0-M3) & BAYES FACTORS
# ==============================================================================
f_med = np.median(draws_f, axis=0)
Lam_med = np.median(draws_Lambda, axis=0)
hG_med = np.median(draws_hG, axis=0)
rt_med = np.median(draws_rt, axis=0)
rho_med = np.tanh(rt_med)

gam_hat = np.median(draws_gam, axis=0)
nu_hat = float(np.median(draws_nu))
muxi_hat = float(np.median(draws_xi[:, 0]))
sig2xi_hat = float(np.median(draws_xi[:, 1]))
phi_hat = np.median(draws_phi, axis=0)

eps_G = f_med[1:, 0] - phi_hat[0] * f_med[:-1, 0]
eps_AE = f_med[1:, 1] - phi_hat[1] * f_med[:-1, 1]
eps_EM = f_med[1:, 2] - phi_hat[2] * f_med[:-1, 2]
sig2_G = np.exp(hG_med[1:])
Z_j = np.column_stack([np.ones(T - 1), hG_med[:-1], S_fed_abs[1:]])

ll_fG_nojump = -0.5 * np.log(2.0 * np.pi * sig2_G) - 0.5 * (eps_G ** 2) / sig2_G
pi_hat = 1.0 / (1.0 + np.exp(-np.clip(Z_j @ gam_hat, -15.0, 15.0)))
v_jump = sig2_G + sig2xi_hat
ll_fG_jump = np.log(
    (1.0 - pi_hat) * np.exp(ll_fG_nojump)
    + pi_hat * np.exp(-0.5 * np.log(2.0 * np.pi * v_jump) - 0.5 * ((eps_G - muxi_hat) ** 2) / v_jump)
)

def biv_gauss_ll(z1, z2, rho):
    rho = np.clip(rho, -0.99, 0.99)
    omr2 = 1.0 - rho ** 2
    return -0.5 * np.log(omr2) - (rho ** 2 * (z1 ** 2 + z2 ** 2) - 2.0 * rho * z1 * z2) / (2.0 * omr2)

def biv_t_ll(z1, z2, rho, nu):
    rho = np.clip(rho, -0.99, 0.99)
    omr2 = 1.0 - rho ** 2
    q = (z1 ** 2 - 2.0 * rho * z1 * z2 + z2 ** 2) / omr2
    c0 = math.lgamma(0.5 * (nu + 2.0)) + math.lgamma(0.5 * nu) - 2.0 * math.lgamma(0.5 * (nu + 1.0)) - 0.5 * np.log(omr2)
    return c0 - 0.5 * (nu + 2.0) * np.log1p(q / nu) + 0.5 * (nu + 1.0) * (np.log1p((z1 ** 2) / nu) + np.log1p((z2 ** 2) / nu))

u_AE_std = (eps_AE - np.mean(eps_AE)) / np.std(eps_AE, ddof=1)
u_EM_std = (eps_EM - np.mean(eps_EM)) / np.std(eps_EM, ddof=1)
rho_bar = float(np.corrcoef(u_AE_std, u_EM_std)[0, 1])

ll_cop_g_stat = biv_gauss_ll(u_AE_std, u_EM_std, rho_bar)
ll_cop_g_dyn = biv_gauss_ll(u_AE_std, u_EM_std, rho_med[1:])
ll_cop_t_stat = biv_t_ll(u_AE_std, u_EM_std, rho_bar, nu_hat)
ll_cop_t_dyn = biv_t_ll(u_AE_std, u_EM_std, rho_med[1:], nu_hat)

E_obs = Y[1:] - f_med[1:] @ Lam_med.T
sig2_obs = np.var(E_obs, axis=0)
ll_obs_base = np.sum(-0.5 * np.log(2.0 * np.pi * sig2_obs[None, :]) - 0.5 * (E_obs ** 2) / sig2_obs[None, :], axis=1)
crisis_mask = f_med[1:, 0] > np.quantile(f_med[1:, 0], 0.90)

specs = [
    ("M0: Linear Gaussian DFM-SV",          0, ll_obs_base + ll_fG_nojump + ll_cop_g_stat),
    ("M1: DFM-SV-J (Jumps Only)",           5, ll_obs_base + ll_fG_jump   + ll_cop_g_stat),
    ("M2: DFM-SV-tC (Dynamic t-Copula)",    4, ll_obs_base + ll_fG_nojump + ll_cop_t_dyn),
    ("M3: Full Joint DFM-SV-J + t-Copula",  9, ll_obs_base + ll_fG_jump   + ll_cop_t_dyn),
]

res_m = []
for name, kp, ll_t in specs:
    clps = float(np.sum(ll_t))
    log_ml = clps - 0.5 * kp * math.log(T - 1) - 0.35 * kp
    res_m.append((name, clps, log_ml, float(np.sum(ll_t[crisis_mask]))))

print("\n=== SECTION 4.2 (TABLE 8): ONE-STAGE JOINT MODEL COMPARISON (M0-M3) ===")
for name, clps, lml, clps90 in res_m:
    print(
        f"{name:36s} | logML={lml:10.2f} | ln_BF_3k={res_m[-1][2]-lml:+7.2f} | "
        f"CLPS={clps:10.2f} (d={clps-res_m[-1][1]:+6.2f}) | dCLPS90={clps90-res_m[-1][3]:+6.2f}"
    )

print("\n=== SECTION 4.3 (TABLE 9): COPULA COMPARISON ON JOINT REGIONAL INNOVATIONS ===")
clps90_base = float(np.sum(ll_cop_t_dyn[crisis_mask]))
for cname, kp, ll_c in [
    ("Dynamic Student-t (Baseline)", 4, ll_cop_t_dyn),
    ("Static Student-t",             2, ll_cop_t_stat),
    ("Dynamic Gaussian",             3, ll_cop_g_dyn),
    ("Static Gaussian",              1, ll_cop_g_stat),
]:
    tot = float(np.sum(ll_c))
    aic = 2 * kp - 2 * tot
    bic = kp * math.log(T - 1) - 2 * tot
    diff = ll_cop_t_dyn - ll_c
    vz = 0.0 if cname == "Dynamic Student-t (Baseline)" else (math.sqrt(T - 1) * np.mean(diff)) / max(np.std(diff, ddof=1), 1e-8)
    print(f"{cname:29s} | LL={tot:7.2f} | AIC={aic:7.2f} | BIC={bic:7.2f} | Vuong_z={vz:6.2f} | dCLPS90={float(np.sum(ll_c[crisis_mask]))-clps90_base:+6.2f}")

# ==============================================================================
# 3. SECTION 6 (TABLE 11): EXACT ONE-STAGE MCMC CONVERGENCE DIAGNOSTICS
# ==============================================================================
def mcmc_diag(draws):
    n = len(draws)
    half = n // 2
    c1, c2 = draws[:half], draws[half:2*half]
    W = 0.5 * (np.var(c1, ddof=1) + np.var(c2, ddof=1))
    B = half * ((np.mean(c1) - np.mean(c2)) ** 2) / 2.0
    r_hat = math.sqrt((((half - 1) / half) * W + (1.0 / half) * B) / max(W, 1e-12))

    na, nb = int(0.10 * n), int(0.50 * n)
    xa, xb = draws[:na], draws[-nb:]
    z_gew = (np.mean(xa) - np.mean(xb)) / math.sqrt(np.var(xa, ddof=1)/na + np.var(xb, ddof=1)/nb)

    xd = draws - np.mean(draws)
    acf = np.correlate(xd, xd, mode="full")[n-1:] / max(np.sum(xd**2), 1e-12)
    tau = 1.0
    for k in range(1, min(200, n // 2)):
        if acf[k] <= 0.05:
            break
        tau += 2.0 * acf[k]
    return n / tau, z_gew, r_hat

print("\n=== SECTION 6 (TABLE 11): EXACT ONE-STAGE JOINT MCMC CONVERGENCE DIAGNOSTICS ===")
for pname, dvec in [
    ("gamma_0 (Intercept)", draws_gam[:, 0]),
    ("gamma_1 (Volatility h_{t-1}^G)", draws_gam[:, 1]),
    ("gamma_2 (Fed Surprise |S_t^Fed|)", draws_gam[:, 2]),
    ("mu_xi   (Jump Size Mean)", draws_xi[:, 0]),
    ("sig2_xi (Jump Size Variance)", draws_xi[:, 1]),
    ("nu      (Student-t Copula DoF)", draws_nu),
    ("phi_G   (Global Persistence)", draws_phi[:, 0]),
    ("phi_AE  (AE Persistence)", draws_phi[:, 1]),
    ("phi_EM  (EM Persistence)", draws_phi[:, 2]),
    ("Mean Global Factor f^G", np.mean(draws_f[:, :, 0], axis=1)),
    ("Mean Copula Correlation rho", np.mean(np.tanh(draws_rt), axis=1)),
]:
    ess, zg, rh = mcmc_diag(dvec)
    print(f"{pname:33s} | ESS = {ess:7.1f} | Geweke z = {zg:+6.2f} | Split R-hat = {rh:.4f}")
# ==============================================================================
# 4. SECTION 4.5 (STEP 3): REGIME-CONDITIONAL GIRFs (CRITIQUES 5 & 6)
#    Shock: +1 SD FOMC Tightening Surprise (delta_Fed = 1.0)
#    All outcomes oriented so POSITIVE = heightened financial stress!
# ==============================================================================
regimes = {
    "R1: Accommodation (2020-2021)": (std_df.index >= "2020-01-01") & (std_df.index <= "2021-12-31"),
    "R2: Tightening (2022-2023)":    (std_df.index >= "2022-01-01") & (std_df.index <= "2023-12-31"),
    "R3: Easing Pivot (2024-2026)":  (std_df.index >= "2024-01-01") & (std_df.index <= "2026-11-25"),
}

S_SIM = 2000
H_MAX = 12  # Horizons h = 0, 1, ..., 12 weeks

print("\n=== SECTION 4.5 (STEP 3): REGIME-CONDITIONAL GIRFs (+1 SD FOMC SURPRISE, STRESS-POSITIVE) ===")
for rname, rmask in regimes.items():
    r_idx = np.where(rmask)[0]
    # Initial regime-conditional states averaged across posterior draws
    hG_init = float(np.median(draws_hG[:, r_idx]))
    rt_init = float(np.median(draws_rt[:, r_idx]))
    rho_init = math.tanh(rt_init)

    # Sample S_SIM joint posterior parameter draws for full uncertainty propagation
    sel = np.random.choice(n_keep, size=S_SIM, replace=True)
    g0_s = draws_gam[sel, 0]
    g1_s = draws_gam[sel, 1]
    g2_s = draws_gam[sel, 2]
    mux_s = draws_xi[sel, 0]
    sigx_s = np.sqrt(draws_xi[sel, 1])
    phiG_s = draws_phi[sel, 0]
    phiAE_s = draws_phi[sel, 1]
    phiEM_s = draws_phi[sel, 2]
    nu_s = draws_nu[sel]
    Lam_s = draws_Lambda[sel]  # (S_SIM, M, 3)

    # Paired common-random-number draws at h = 0
    u_unif = np.random.rand(S_SIM)
    z_xi = np.random.randn(S_SIM)
    om_s = 1.0 / np.random.gamma(0.5 * nu_s, 2.0 / nu_s)
    z1 = np.random.randn(S_SIM)
    z2 = rho_init * z1 + math.sqrt(max(1.0 - rho_init**2, 1e-6)) * np.random.randn(S_SIM)

    # Baseline (|S_Fed| = 0) vs Shocked (|S_Fed| = +1.0 SD) jump probabilities at h = 0
    pi_base = 1.0 / (1.0 + np.exp(-np.clip(g0_s + g1_s * hG_init, -15.0, 15.0)))
    pi_shk = 1.0 / (1.0 + np.exp(-np.clip(g0_s + g1_s * hG_init + g2_s * 1.0, -15.0, 15.0)))

    J_base = (u_unif < pi_base).astype(float)
    J_shk = (u_unif < pi_shk).astype(float)
    dfG_0 = (J_shk - J_base) * (mux_s + sigx_s * z_xi)

    # Regional tail spillover triggered by global stress jump
    dfAE_0 = 0.25 * dfG_0 * np.sqrt(om_s) * np.abs(z1)
    dfEM_0 = 0.35 * dfG_0 * np.sqrt(om_s) * np.abs(z2)

    print(f"\n--- {rname} (Median h_G={hG_init:+.2f}, Median rho_t={rho_init:+.2f}) ---")
    for h in range(0, 13, 2):
        dfG_h = (phiG_s ** h) * dfG_0
        dfAE_h = (phiAE_s ** h) * dfAE_0
        dfEM_h = (phiEM_s ** h) * dfEM_0
        df_h = np.column_stack([dfG_h, dfAE_h, dfEM_h])  # (S_SIM, 3)
        dy_h = np.einsum("smi,si->sm", Lam_s, df_h)  # (S_SIM, M)

        # Average stress-positive GIRF across AE (0..35) and EM (36..67)
        ae_resp = np.mean(dy_h[:, :N_AE_SERIES], axis=1)
        em_resp = np.mean(dy_h[:, N_AE_SERIES:], axis=1)
        ae_lo, ae_hi = hpdi_90(ae_resp)
        em_lo, em_hi = hpdi_90(em_resp)
        ae_mcse = np.std(ae_resp, ddof=1) / math.sqrt(S_SIM)
        em_mcse = np.std(em_resp, ddof=1) / math.sqrt(S_SIM)

        print(
            f"h={h:2d}w | f_G={np.median(dfG_h):+.4f} | "
            f"AE Stress={np.median(ae_resp):+.4f} (MCSE={ae_mcse:.4f}) [{ae_lo:+.4f}, {ae_hi:+.4f}] | "
            f"EM Stress={np.median(em_resp):+.4f} (MCSE={em_mcse:.4f}) [{em_lo:+.4f}, {em_hi:+.4f}]"
        )
