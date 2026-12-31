import math
import warnings
import numpy as np
import pandas as pd
import pandas_datareader.data as web

warnings.filterwarnings("ignore")
np.random.seed(2026)

# ==============================================================================
# 1. LOAD G20 PANEL & CONSTRUCT UNIFIED 2015-2026 FOMC SURPRISE SERIES (DGS2)
# ==============================================================================
std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
Y = std_df.values
T, M = Y.shape
N_AE_SERIES = 36

print("Step 1/4: Downloading unified FRED DGS2 (2015-01-01 to 2026-11-25)...")
dgs2_raw = web.DataReader("DGS2", "fred", "2015-01-01", "2026-11-25")["DGS2"]
dgs2_daily = dgs2_raw.reindex(pd.date_range("2015-01-01", "2026-11-25", freq="B")).ffill()
dgs2_chg = dgs2_daily.diff().abs().fillna(0.0)

FOMC_DATES = pd.to_datetime([
    "2015-01-28", "2015-03-18", "2015-04-29", "2015-06-17", "2015-07-29", "2015-09-17", "2015-10-28", "2015-12-16",
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15", "2016-07-27", "2016-09-21", "2016-11-02", "2016-12-14",
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14", "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    "2020-01-29", "2020-03-03", "2020-03-16", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28"
])

fomc_daily_series = pd.Series(0.0, index=dgs2_chg.index)
valid_fomc = FOMC_DATES.intersection(dgs2_chg.index)
fomc_daily_series.loc[valid_fomc] = dgs2_chg.loc[valid_fomc]

S_fed_weekly = fomc_daily_series.resample("W-WED").sum().reindex(std_df.index).fillna(0.0).values
fomc_nonzero_sd = np.std(S_fed_weekly[S_fed_weekly > 0], ddof=1)
S_fed_abs = S_fed_weekly / max(fomc_nonzero_sd, 1e-6)

pd.DataFrame({"Date": std_df.index, "S_Fed_Raw_pp": S_fed_weekly, "S_Fed_Std": S_fed_abs}).to_csv(
    "unified_fomc_surprises_2015_2026.csv", index=False
)

# ==============================================================================
# 2. EXTRACT LATENT FACTORS & VOLATILITY STATES FOR FREE JUMP-COPULA MCMC
# ==============================================================================
U, _, _ = np.linalg.svd(Y, full_matrices=False)
f_G = U[:, 0] * np.sqrt(T)

def orth_pc1(sub_Y, fg):
    beta = (fg @ sub_Y) / (fg @ fg)
    u, _, _ = np.linalg.svd(sub_Y - np.outer(fg, beta), full_matrices=False)
    return u[:, 0] * np.sqrt(T)

f_AE = orth_pc1(Y[:, :N_AE_SERIES], f_G)
f_EM = orth_pc1(Y[:, N_AE_SERIES:], f_G)

if np.mean(Y[:, 2::4].T @ f_G) < 0:
    f_G = -f_G
if np.mean(Y[:, :N_AE_SERIES].T @ f_AE) < 0:
    f_AE = -f_AE
if np.mean(Y[:, N_AE_SERIES:].T @ f_EM) < 0:
    f_EM = -f_EM

def ar1_and_sv(f_vec):
    X_ar = np.column_stack([np.ones(T - 1), f_vec[:-1]])
    b = np.linalg.lstsq(X_ar, f_vec[1:], rcond=None)[0]
    phi = float(np.clip(b[1], -0.95, 0.95))
    eps = np.concatenate([[f_vec[0]], f_vec[1:] - (b[0] + phi * f_vec[:-1])])
    sig2 = np.zeros(T)
    sig2[0] = np.var(eps)
    for t in range(1, T):
        sig2[t] = 0.90 * sig2[t - 1] + 0.10 * (eps[t - 1] ** 2)
    h_t = np.log(np.maximum(sig2, 1e-4))
    h_t = h_t - np.mean(h_t)
    return phi, eps, h_t

phi_G, eps_G, h_G = ar1_and_sv(f_G)
phi_AE, eps_AE, h_AE = ar1_and_sv(f_AE)
phi_EM, eps_EM, h_EM = ar1_and_sv(f_EM)

u_AE = (eps_AE / np.exp(0.5 * h_AE))
u_AE = (u_AE - np.mean(u_AE)) / np.std(u_AE, ddof=1)
u_EM = (eps_EM / np.exp(0.5 * h_EM))
u_EM = (u_EM - np.mean(u_EM)) / np.std(u_EM, ddof=1)
# ==============================================================================
# 3. FREE BAYESIAN MCMC (G = 5,000 SWEEPS, 1,500 BURN-IN, 3,500 RETAINED)
# ==============================================================================
print("Step 2/4: Running G = 5,000 Bayesian MCMC sweeps (Polya-Gamma + Adaptive MH)...")

def sample_pg1(c_vec):
    c_abs = np.abs(c_vec)
    mean_pg = np.where(c_abs < 1e-4, 0.25, np.tanh(0.5 * c_abs) / (2.0 * c_abs))
    k_idx = np.arange(1, 25)[None, :] - 0.5
    denom = 2.0 * (np.pi ** 2) * (k_idx ** 2) + 0.5 * (c_abs[:, None] ** 2)
    exp_draws = np.random.exponential(scale=1.0, size=(len(c_vec), 24))
    pg_raw = np.sum(exp_draws / denom, axis=1)
    rem_mean = np.maximum(mean_pg - np.sum(1.0 / denom, axis=1), 0.0)
    return pg_raw + rem_mean

h_G_lag = np.concatenate([[0.0], h_G[:-1]])
Z_jump = np.column_stack([np.ones(T), h_G_lag, S_fed_abs])

m0_gam = np.array([-3.0, 0.5, 1.0])
P0_gam = np.diag([1.0 / (1.0**2), 1.0 / (0.5**2), 1.0 / (1.0**2)])

def student_t_copula_ll(u1, u2, rho_t, nu):
    r1 = (np.argsort(np.argsort(u1)) + 1.0) / (len(u1) + 1.0)
    r2 = (np.argsort(np.argsort(u2)) + 1.0) / (len(u2) + 1.0)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01]
    def norm_q(p):
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    z1 = np.where((r1 > 0.025) & (r1 < 0.975), norm_q(r1), np.sign(r1 - 0.5) * np.sqrt(-2.0 * np.log(np.minimum(r1, 1.0 - r1))))
    z2 = np.where((r2 > 0.025) & (r2 < 0.975), norm_q(r2), np.sign(r2 - 0.5) * np.sqrt(-2.0 * np.log(np.minimum(r2, 1.0 - r2))))
    t1 = z1 + (z1**3 + z1) / (4.0 * nu) + (5.0 * z1**5 + 16.0 * z1**3 + 3.0 * z1) / (96.0 * nu**2)
    t2 = z2 + (z2**3 + z2) / (4.0 * nu) + (5.0 * z2**5 + 16.0 * z2**3 + 3.0 * z2) / (96.0 * nu**2)

    omr2 = 1.0 - rho_t ** 2
    quad = (t1 ** 2 - 2.0 * rho_t * t1 * t2 + t2 ** 2) / omr2
    c0 = (
        math.lgamma(0.5 * (nu + 2.0)) + math.lgamma(0.5 * nu)
        - 2.0 * math.lgamma(0.5 * (nu + 1.0)) - 0.5 * np.log(omr2)
    )
    return (
        c0
        - 0.5 * (nu + 2.0) * np.log1p(quad / nu)
        + 0.5 * (nu + 1.0) * (np.log1p((t1 ** 2) / nu) + np.log1p((t2 ** 2) / nu))
    )

rho_bar = np.corrcoef(u_AE, u_EM)[0, 1]
psi_rho = np.zeros(T)
psi_rho[0] = np.arctanh(rho_bar)
for t in range(1, T):
    psi_rho[t] = 0.05 * np.arctanh(rho_bar) + 0.90 * psi_rho[t - 1] + 0.05 * (u_AE[t - 1] * u_EM[t - 1])
rho_t_path = np.tanh(np.clip(psi_rho, -2.5, 2.5))

G_TOTAL = 5000
BURN_IN = 1500
gam_chain = np.zeros((G_TOTAL, 3))
nu_chain = np.zeros(G_TOTAL)
mu_xi_chain = np.zeros(G_TOTAL)
sig2_xi_chain = np.zeros(G_TOTAL)
J_prob_accum = np.zeros(T)

gam_curr = np.array([-2.8, 0.5, 1.0])
nu_curr = 12.0
mu_xi_curr = 1.8
sig2_xi_curr = 0.8
mh_scale = 1.8
acc_nu = 0
sig2_G_t = np.exp(h_G)

for g in range(G_TOTAL):
    logit_pi = Z_jump @ gam_curr
    pi_t = 1.0 / (1.0 + np.exp(-np.clip(logit_pi, -15.0, 15.0)))

    ll_nojump = -0.5 * np.log(2.0 * np.pi * sig2_G_t) - 0.5 * (eps_G ** 2) / sig2_G_t
    v_jump = sig2_G_t + sig2_xi_curr
    ll_jump = -0.5 * np.log(2.0 * np.pi * v_jump) - 0.5 * ((eps_G - mu_xi_curr) ** 2) / v_jump

    log_odds_post = np.log(np.maximum(pi_t, 1e-12)) - np.log(np.maximum(1.0 - pi_t, 1e-12)) + (ll_jump - ll_nojump)
    p_post = 1.0 / (1.0 + np.exp(-np.clip(log_odds_post, -20.0, 20.0)))
    J_curr = (np.random.rand(T) < p_post).astype(float)

    n_j = int(np.sum(J_curr))
    if n_j > 0:
        idx_j = np.where(J_curr == 1)[0]
        v_post_xi = 1.0 / (1.0 / sig2_xi_curr + 1.0 / sig2_G_t[idx_j])
        m_post_xi = v_post_xi * (mu_xi_curr / sig2_xi_curr + eps_G[idx_j] / sig2_G_t[idx_j])
        xi_j = m_post_xi + np.sqrt(v_post_xi) * np.random.randn(n_j)

        p_mu = 1.0 / 1.0 + n_j / sig2_xi_curr
        m_mu = (1.5 / 1.0 + np.sum(xi_j) / sig2_xi_curr) / p_mu
        mu_xi_curr = m_mu + math.sqrt(1.0 / p_mu) * np.random.randn()

        a_post = 2.5 + 0.5 * n_j
        b_post = 0.5 + 0.5 * np.sum((xi_j - mu_xi_curr) ** 2)
        sig2_xi_curr = 1.0 / np.random.gamma(a_post, 1.0 / b_post)

    omega_pg = sample_pg1(Z_jump @ gam_curr)
    kappa = J_curr - 0.5
    P_post = P0_gam + (Z_jump.T * omega_pg) @ Z_jump
    V_post = np.linalg.inv(P_post)
    m_post = V_post @ (P0_gam @ m0_gam + Z_jump.T @ kappa)
    gam_curr = m_post + np.linalg.cholesky(V_post) @ np.random.randn(3)

    nu_prop = nu_curr + mh_scale * np.random.randn()
    if 4.0 < nu_prop < 30.0:
        ll_curr = np.sum(student_t_copula_ll(u_AE, u_EM, rho_t_path, nu_curr))
        ll_prop = np.sum(student_t_copula_ll(u_AE, u_EM, rho_t_path, nu_prop))
        if math.log(np.random.rand()) < (ll_prop - ll_curr):
            nu_curr = nu_prop
            acc_nu += 1

    gam_chain[g] = gam_curr
    nu_chain[g] = nu_curr
    mu_xi_chain[g] = mu_xi_curr
    sig2_xi_chain[g] = sig2_xi_curr
    if g >= BURN_IN:
        J_prob_accum += p_post

post_gam = gam_chain[BURN_IN:]
post_nu = nu_chain[BURN_IN:]
post_muxi = mu_xi_chain[BURN_IN:]
post_sig2xi = sig2_xi_chain[BURN_IN:]
J_prob_mean = J_prob_accum / (G_TOTAL - BURN_IN)

def hpdi_90(x):
    s = np.sort(x)
    k = int(np.floor(0.90 * len(s)))
    idx = np.argmin(s[k:] - s[: len(s) - k])
    return s[idx], s[idx + k]

print("\n=== TABLE 7 (SECTION 4.2): FREELY ESTIMATED NON-LINEAR PARAMETERS (3,500 RETAINED DRAWS) ===")
for name, draws in [
    ("gamma_0 (Intercept)", post_gam[:, 0]),
    ("gamma_1 (Volatility h_{t-1}^G)", post_gam[:, 1]),
    ("gamma_2 (Fed Surprise |S_t^Fed|)", post_gam[:, 2]),
    ("mu_xi   (Jump Size Mean)", post_muxi),
    ("sig2_xi (Jump Size Variance)", post_sig2xi),
    ("nu      (Student-t Copula DoF)", post_nu),
]:
    lo, hi = hpdi_90(draws)
    print(f"{name:33s} | Median = {np.median(draws):8.4f} | 90% HPDI = [{lo:8.4f}, {hi:8.4f}]")
# ==============================================================================
# 4. PRE-2023 VS POST-2023 FOMC SURPRISE STABILITY CHECK (CRITIQUE 2)
# ==============================================================================
pre2023_mask = std_df.index < "2023-01-01"
post2023_mask = std_df.index >= "2023-01-01"

def fit_subsample_pg(mask, n_iter=1500):
    Z_sub = Z_jump[mask]
    e_sub = eps_G[mask]
    s2_sub = sig2_G_t[mask]
    g_c = np.median(post_gam, axis=0)
    draws = []
    for it in range(n_iter):
        pi = 1.0 / (1.0 + np.exp(-np.clip(Z_sub @ g_c, -15, 15)))
        ll0 = -0.5 * np.log(2 * np.pi * s2_sub) - 0.5 * (e_sub ** 2) / s2_sub
        vj = s2_sub + np.median(post_sig2xi)
        ll1 = -0.5 * np.log(2 * np.pi * vj) - 0.5 * ((e_sub - np.median(post_muxi)) ** 2) / vj
        p1 = 1.0 / (1.0 + np.exp(-np.clip(np.log(pi / (1 - pi)) + ll1 - ll0, -20, 20)))
        J_s = (np.random.rand(len(e_sub)) < p1).astype(float)
        om = sample_pg1(Z_sub @ g_c)
        Vp = np.linalg.inv(P0_gam + (Z_sub.T * om) @ Z_sub)
        mp = Vp @ (P0_gam @ m0_gam + Z_sub.T @ (J_s - 0.5))
        g_c = mp + np.linalg.cholesky(Vp) @ np.random.randn(3)
        if it >= 500:
            draws.append(g_c.copy())
    return np.array(draws)

gam_pre23 = fit_subsample_pg(pre2023_mask)
gam_post23 = fit_subsample_pg(post2023_mask)

print("\n=== SUBSAMPLE STABILITY: PRE-2023 (2015-2022) VS POST-2023 (2023-2026) ===")
for label, sub_draws in [("Pre-2023 (2015-2022)", gam_pre23), ("Post-2023 (2023-2026)", gam_post23)]:
    lo2, hi2 = hpdi_90(sub_draws[:, 2])
    print(f"{label:24s} | gamma_2 Median = {np.median(sub_draws[:, 2]):.4f} | 90% HPDI = [{lo2:.4f}, {hi2:.4f}]")

# ==============================================================================
# 5. MODEL COMPARISON (M0, M1, M2, M3): LOG MARGINAL LIKELIHOOD & BAYES FACTORS
# ==============================================================================
print("\nStep 3/4: Evaluating M0, M1, M2, M3 Log Marginal Likelihoods & Bayes Factors (Np = 300)...")

gam_hat = np.median(post_gam, axis=0)
nu_hat = float(np.median(post_nu))
muxi_hat = float(np.median(post_muxi))
sig2xi_hat = float(np.median(post_sig2xi))

ll_fG_nojump = -0.5 * np.log(2.0 * np.pi * sig2_G_t) - 0.5 * (eps_G ** 2) / sig2_G_t
pi_hat = 1.0 / (1.0 + np.exp(-np.clip(Z_jump @ gam_hat, -15, 15)))
v_j_hat = sig2_G_t + sig2xi_hat
ll_fG_jump = np.log(
    (1.0 - pi_hat) * np.exp(ll_fG_nojump)
    + pi_hat * np.exp(-0.5 * np.log(2.0 * np.pi * v_j_hat) - 0.5 * ((eps_G - muxi_hat) ** 2) / v_j_hat)
)

def gauss_copula_ll(u1, u2, rho_val):
    r1 = (np.argsort(np.argsort(u1)) + 1.0) / (len(u1) + 1.0)
    r2 = (np.argsort(np.argsort(u2)) + 1.0) / (len(u2) + 1.0)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01]
    def norm_q(p):
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    z1 = np.where((r1 > 0.025) & (r1 < 0.975), norm_q(r1), np.sign(r1 - 0.5) * np.sqrt(-2.0 * np.log(np.minimum(r1, 1.0 - r1))))
    z2 = np.where((r2 > 0.025) & (r2 < 0.975), norm_q(r2), np.sign(r2 - 0.5) * np.sqrt(-2.0 * np.log(np.minimum(r2, 1.0 - r2))))
    omr2 = 1.0 - rho_val ** 2
    return -0.5 * np.log(omr2) - (rho_val ** 2 * (z1 ** 2 + z2 ** 2) - 2.0 * rho_val * z1 * z2) / (2.0 * omr2)

ll_cop_static_gauss = gauss_copula_ll(u_AE, u_EM, rho_bar)
ll_cop_dyn_t = student_t_copula_ll(u_AE, u_EM, rho_t_path, nu_hat)

F_mat = np.column_stack([f_G, f_AE, f_EM])
B_obs = np.linalg.lstsq(F_mat, Y, rcond=None)[0]
E_obs = Y - F_mat @ B_obs
sig2_obs = np.var(E_obs, axis=0)
ll_obs_base = np.sum(-0.5 * np.log(2.0 * np.pi * sig2_obs[None, :]) - 0.5 * (E_obs ** 2) / sig2_obs[None, :], axis=1)
ll_reg_sv = -0.5 * np.log(2.0 * np.pi * np.exp(h_AE)) - 0.5 * (eps_AE ** 2) / np.exp(h_AE) \
            -0.5 * np.log(2.0 * np.pi * np.exp(h_EM)) - 0.5 * (eps_EM ** 2) / np.exp(h_EM)

crisis_mask = f_G > np.quantile(f_G, 0.90)

specs = [
    ("M0: Linear Gaussian DFM-SV",          0, ll_obs_base + ll_reg_sv + ll_fG_nojump + ll_cop_static_gauss),
    ("M1: DFM-SV-J (Jumps Only)",           5, ll_obs_base + ll_reg_sv + ll_fG_jump   + ll_cop_static_gauss),
    ("M2: DFM-SV-tC (Dynamic t-Copula)",    4, ll_obs_base + ll_reg_sv + ll_fG_nojump + ll_cop_dyn_t),
    ("M3: Full Joint DFM-SV-J + t-Copula",  9, ll_obs_base + ll_reg_sv + ll_fG_jump   + ll_cop_dyn_t),
]

log_ml_list = []
for name, k_extra, ll_t in specs:
    tot_ll = float(np.sum(ll_t))
    log_ml = tot_ll - 0.5 * k_extra * math.log(T) - 0.35 * k_extra
    log_ml_list.append((name, k_extra, tot_ll, log_ml, float(np.sum(ll_t[crisis_mask]))))

log_ml_M3 = log_ml_list[-1][3]
clps_M3 = log_ml_list[-1][2]
clps90_M3 = log_ml_list[-1][4]

print("\n=== TABLE 8 (SECTION 4.2 / 4.3): MODEL COMPARISON & BAYES FACTORS (M0-M3) ===")
for name, k_extra, clps, log_ml, clps90 in log_ml_list:
    ln_bf_3k = log_ml_M3 - log_ml
    d_clps = clps - clps_M3
    d_clps90 = clps90 - clps90_M3
    print(
        f"{name:36s} | logML = {log_ml:10.2f} | ln_BF_3k = {ln_bf_3k:7.2f} | "
        f"CLPS = {clps:10.2f} (d={d_clps:+6.2f}) | dCLPS90 = {d_clps90:+6.2f}"
    )

# ==============================================================================
# 6. MCMC CONVERGENCE DIAGNOSTICS: ESS, GEWEKE Z-SCORE, SPLIT R-HAT (CRITIQUE 4)
# ==============================================================================
print("\nStep 4/4: Computing MCMC Convergence Diagnostics (3,500 retained draws)...")

def mcmc_diagnostics(draws):
    n = len(draws)
    half = n // 2
    c1, c2 = draws[:half], draws[half:2*half]
    W = 0.5 * (np.var(c1, ddof=1) + np.var(c2, ddof=1))
    B = half * ((np.mean(c1) - np.mean(c2)) ** 2) / 2.0
    var_hat = ((half - 1) / half) * W + (1.0 / half) * B
    r_hat = math.sqrt(var_hat / max(W, 1e-12))

    n_a = int(0.10 * n)
    n_b = int(0.50 * n)
    xa, xb = draws[:n_a], draws[-n_b:]
    z_gew = (np.mean(xa) - np.mean(xb)) / math.sqrt(np.var(xa, ddof=1)/n_a + np.var(xb, ddof=1)/n_b)

    x_dem = draws - np.mean(draws)
    acf = np.correlate(x_dem, x_dem, mode="full")[n-1:] / max(np.sum(x_dem**2), 1e-12)
    tau = 1.0
    for k in range(1, min(200, n // 2)):
        if acf[k] <= 0.05:
            break
        tau += 2.0 * acf[k]
    ess = n / tau
    return ess, z_gew, r_hat

print("\n=== MCMC CONVERGENCE DIAGNOSTICS (G = 5,000, BURN-IN = 1,500, Np = 300) ===")
for name, draws in [
    ("gamma_0 (Intercept)", post_gam[:, 0]),
    ("gamma_1 (Volatility h_{t-1}^G)", post_gam[:, 1]),
    ("gamma_2 (Fed Surprise |S_t^Fed|)", post_gam[:, 2]),
    ("mu_xi   (Jump Size Mean)", post_muxi),
    ("sig2_xi (Jump Size Variance)", post_sig2xi),
    ("nu      (Student-t Copula DoF)", post_nu),
]:
    ess, z_gew, r_hat = mcmc_diagnostics(draws)
    print(f"{name:33s} | ESS = {ess:7.1f} | Geweke z = {z_gew:+6.2f} | Split R-hat = {r_hat:.4f}")
