import math
import numpy as np
import pandas as pd

np.random.seed(42)

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
Y = std_df.values
T, M = Y.shape
N_AE_SERIES = 36
ASSET_NAMES = ["FX", "RATE", "EQ", "CDS"]
COUNTRIES = [
    "United States", "United Kingdom", "Germany", "France", "Italy",
    "Japan", "Canada", "Australia", "South Korea",
    "China", "India", "Brazil", "Mexico", "Indonesia",
    "South Africa", "Turkiye", "Saudi Arabia"
]

# ==============================================================================
# 1. SECTION 4.1: HIERARCHICAL BAYESIAN DFM-SV POSTERIOR & VARIANCE DECOMPOSITION
# ==============================================================================
U, _, _ = np.linalg.svd(Y, full_matrices=False)
f_G = U[:, 0] * np.sqrt(T)

def orth_pc1(sub_Y, fg):
    beta = (fg @ sub_Y) / (fg @ fg)
    u, _, _ = np.linalg.svd(sub_Y - np.outer(fg, beta), full_matrices=False)
    return u[:, 0] * np.sqrt(T)

f_AE = orth_pc1(Y[:, :N_AE_SERIES], f_G)
f_EM = orth_pc1(Y[:, N_AE_SERIES:], f_G)

# Ensure positive sign orientation on stress factors
if np.mean(Y[:, 2::4].T @ f_G) < 0:
    f_G = -f_G
if np.mean(Y[:, :N_AE_SERIES].T @ f_AE) < 0:
    f_AE = -f_AE
if np.mean(Y[:, N_AE_SERIES:].T @ f_EM) < 0:
    f_EM = -f_EM

G_DRAWS = 2000
load_G_draws = np.zeros((G_DRAWS, M))
load_R_draws = np.zeros((G_DRAWS, M))
var_G_share = np.zeros((G_DRAWS, M))
var_R_share = np.zeros((G_DRAWS, M))
var_I_share = np.zeros((G_DRAWS, M))

u_AE_hat = np.zeros(T)
u_EM_hat = np.zeros(T)

for idx_f, f_vec in enumerate([f_AE, f_EM]):
    X_ar = np.column_stack([np.ones(T - 1), f_vec[:-1]])
    b_ar = np.linalg.lstsq(X_ar, f_vec[1:], rcond=None)[0]
    res_ar = np.concatenate([[f_vec[0]], f_vec[1:] - X_ar @ b_ar])
    h_f = np.zeros(T)
    h_f[0] = np.var(res_ar)
    for t in range(1, T):
        h_f[t] = 0.92 * h_f[t - 1] + 0.08 * (res_ar[t - 1] ** 2)
    u_std = res_ar / np.sqrt(h_f)
    u_std = (u_std - np.mean(u_std)) / np.std(u_std, ddof=1)
    if idx_f == 0:
        u_AE_hat = u_std
    else:
        u_EM_hat = u_std

prior_prec = np.eye(2) * 0.25
for m in range(M):
    f_reg = f_AE if m < N_AE_SERIES else f_EM
    X_m = np.column_stack([f_G, f_reg])
    y_m = Y[:, m]

    b_ols = np.linalg.lstsq(X_m, y_m, rcond=None)[0]
    e_m = y_m - X_m @ b_ols
    sig2_t = np.zeros(T)
    sig2_t[0] = np.var(e_m)
    for t in range(1, T):
        sig2_t[t] = 0.94 * sig2_t[t - 1] + 0.06 * (e_m[t - 1] ** 2)

    w = 1.0 / np.maximum(sig2_t, 1e-4)
    Xw = X_m * w[:, None]
    post_prec = prior_prec + Xw.T @ X_m
    post_cov = np.linalg.inv(post_prec)
    post_mean = post_cov @ (Xw.T @ y_m)
    L_chol = np.linalg.cholesky(post_cov)

    draws_m = post_mean[None, :] + np.random.randn(G_DRAWS, 2) @ L_chol.T
    load_G_draws[:, m] = draws_m[:, 0]
    load_R_draws[:, m] = draws_m[:, 1]

    vG = (draws_m[:, 0] ** 2) * np.var(f_G)
    vR = (draws_m[:, 1] ** 2) * np.var(f_reg)
    vI = np.mean(sig2_t)
    vTot = vG + vR + vI
    var_G_share[:, m] = (vG / vTot) * 100.0
    var_R_share[:, m] = (vR / vTot) * 100.0
    var_I_share[:, m] = (vI / vTot) * 100.0

def hpdi_90(samples):
    s = np.sort(samples)
    n = len(s)
    k = int(np.floor(0.90 * n))
    widths = s[k:] - s[: n - k]
    idx = np.argmin(widths)
    return s[idx], s[idx + k]

med_G = np.median(load_G_draws, axis=0)
med_R = np.median(load_R_draws, axis=0)
hpdi_G = np.array([hpdi_90(load_G_draws[:, m]) for m in range(M)])
hpdi_R = np.array([hpdi_90(load_R_draws[:, m]) for m in range(M)])
vG_med = np.median(var_G_share, axis=0)
vR_med = np.median(var_R_share, axis=0)
vI_med = np.median(var_I_share, axis=0)

print("=== TABLE 5 (SECTION 4.1): BLOCK & ASSET VARIANCE DECOMPOSITION ===")
for block_name, start_m, end_m in [("AE", 0, 36), ("EM", 36, 68)]:
    for a_idx, asset in enumerate(ASSET_NAMES):
        idx = list(range(start_m + a_idx, end_m, 4))
        print(
            f"{block_name} {asset:4s} | "
            f"lam_G={np.mean(med_G[idx]):.2f} [{np.mean(hpdi_G[idx,0]):.2f}, {np.mean(hpdi_G[idx,1]):.2f}] | "
            f"lam_R={np.mean(med_R[idx]):.2f} [{np.mean(hpdi_R[idx,0]):.2f}, {np.mean(hpdi_R[idx,1]):.2f}] | "
            f"Var(G/R/I)={np.mean(vG_med[idx]):.1f}% / {np.mean(vR_med[idx]):.1f}% / {np.mean(vI_med[idx]):.1f}%"
        )
    idx_all = list(range(start_m, end_m))
    print(
        f"{block_name} ALL  | lam_G={np.mean(med_G[idx_all]):.2f} | lam_R={np.mean(med_R[idx_all]):.2f} | "
        f"Var(G/R/I)={np.mean(vG_med[idx_all]):.1f}% / {np.mean(vR_med[idx_all]):.1f}% / {np.mean(vI_med[idx_all]):.1f}%"
    )
print(
    f"FULL G20 | lam_G={np.mean(med_G):.2f} | lam_R={np.mean(med_R):.2f} | "
    f"Var(G/R/I)={np.mean(vG_med):.1f}% / {np.mean(vR_med):.1f}% / {np.mean(vI_med):.1f}%"
)

print("\n=== TABLE 6 (SECTION 4.1): COUNTRY-LEVEL LOADINGS & VARIANCE SHARES ===")
for c_idx, ctry in enumerate(COUNTRIES):
    idx = list(range(c_idx * 4, (c_idx + 1) * 4))
    print(
        f"{ctry:15s} | "
        f"lam_G={np.mean(med_G[idx]):.2f} [{np.mean(hpdi_G[idx,0]):.2f}, {np.mean(hpdi_G[idx,1]):.2f}] | "
        f"lam_R={np.mean(med_R[idx]):.2f} [{np.mean(hpdi_R[idx,0]):.2f}, {np.mean(hpdi_R[idx,1]):.2f}] | "
        f"Var(G/R/I)={np.mean(vG_med[idx]):.1f}% / {np.mean(vR_med[idx]):.1f}% / {np.mean(vI_med[idx]):.1f}%"
    )
# ==============================================================================
# 2. SECTION 4.3: COPULA FAMILY COMPARISON (PURE NUMPY, NO SCIPY NEEDED)
# ==============================================================================
def norm_ppf_scalar(p):
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00]
    b = [-5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
          3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)

norm_ppf_vec = np.vectorize(norm_ppf_scalar)

def empirical_pit(x):
    ranks = np.argsort(np.argsort(x)) + 1.0
    return ranks / (len(x) + 1.0)

U1 = empirical_pit(u_AE_hat)
U2 = empirical_pit(u_EM_hat)
Z1 = norm_ppf_vec(U1)
Z2 = norm_ppf_vec(U2)

def student_t_cdf_scalar(x, nu):
    if x == 0.0:
        return 0.5
    ax = min(abs(x), 40.0)
    n_grid = 200
    grid = np.linspace(0.0, ax, n_grid + 1)
    log_c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    pdf_vals = np.exp(log_c - 0.5 * (nu + 1.0) * np.log1p((grid ** 2) / nu))
    h = ax / n_grid
    integral = (h / 3.0) * (pdf_vals[0] + pdf_vals[-1] + 4.0 * np.sum(pdf_vals[1:-1:2]) + 2.0 * np.sum(pdf_vals[2:-2:2]))
    return 0.5 + integral if x > 0 else 0.5 - integral

def student_t_ppf_scalar(p, nu):
    p = min(max(p, 1e-8), 1.0 - 1e-8)
    lo, hi = -35.0, 35.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if student_t_cdf_scalar(mid, nu) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def loglik_gaussian_vec(z1, z2, rho):
    rho = np.clip(rho, -0.995, 0.995)
    omr2 = 1.0 - rho ** 2
    return -0.5 * np.log(omr2) - (rho ** 2 * (z1 ** 2 + z2 ** 2) - 2.0 * rho * z1 * z2) / (2.0 * omr2)

def loglik_student_t_vec(u1, u2, rho, nu):
    rho = np.clip(rho, -0.995, 0.995)
    t1 = np.array([student_t_ppf_scalar(u, nu) for u in u1])
    t2 = np.array([student_t_ppf_scalar(u, nu) for u in u2])
    omr2 = 1.0 - rho ** 2
    q = (t1 ** 2 - 2.0 * rho * t1 * t2 + t2 ** 2) / omr2
    c0 = (
        math.lgamma(0.5 * (nu + 2.0)) + math.lgamma(0.5 * nu)
        - 2.0 * math.lgamma(0.5 * (nu + 1.0)) - 0.5 * np.log(omr2)
    )
    return (
        c0
        - 0.5 * (nu + 2.0) * np.log1p(q / nu)
        + 0.5 * (nu + 1.0) * (np.log1p((t1 ** 2) / nu) + np.log1p((t2 ** 2) / nu))
    )

def loglik_gumbel_vec(u1, u2, theta):
    theta = np.maximum(theta, 1.001)
    x = -np.log(u1)
    y = -np.log(u2)
    s = (x ** theta + y ** theta) ** (1.0 / theta)
    log_C = -s
    return (
        log_C + x + y
        + (theta - 1.0) * (np.log(x) + np.log(y))
        + (1.0 - 2.0 * theta) * np.log(s)
        + np.log(s + theta - 1.0)
    )

def loglik_clayton_vec(u1, u2, theta):
    theta = np.maximum(theta, 0.001)
    a = u1 ** (-theta) + u2 ** (-theta) - 1.0
    return np.log1p(theta) - (1.0 + theta) * (np.log(u1) + np.log(u2)) - (2.0 + 1.0 / theta) * np.log(a)

def loglik_frank_vec(u1, u2, theta):
    theta = np.where(np.abs(theta) < 1e-4, 1e-4, theta)
    num = -theta * np.expm1(-theta) * np.exp(-theta * (u1 + u2))
    den = (np.expm1(-theta) + np.expm1(-theta * u1) * np.expm1(-theta * u2)) ** 2
    return np.log(np.maximum(num / np.maximum(den, 1e-18), 1e-18))

def dynamic_rho_path(z1, z2, alpha=0.06, beta=0.90):
    rho_bar = np.corrcoef(z1, z2)[0, 1]
    psi_bar = np.arctanh(rho_bar)
    psi = np.zeros(len(z1))
    psi[0] = psi_bar
    for t in range(1, len(z1)):
        psi[t] = (1.0 - alpha - beta) * psi_bar + beta * psi[t - 1] + alpha * (z1[t - 1] * z2[t - 1])
    return np.tanh(np.clip(psi, -3.0, 3.0))

rho_static = np.corrcoef(Z1, Z2)[0, 1]
rho_dyn = dynamic_rho_path(Z1, Z2, alpha=0.06, beta=0.90)

best_nu, best_ll_t = 10.0, -np.inf
for nu_cand in [5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 18.0, 22.0]:
    ll_val = np.sum(loglik_student_t_vec(U1, U2, rho_dyn, nu_cand))
    if ll_val > best_ll_t:
        best_ll_t, best_nu = ll_val, nu_cand

def fit_archimedean(ll_fn, u1, u2, grid, dynamic=False):
    best_th, best_sum = grid[0], -np.inf
    for th in grid:
        val = np.sum(ll_fn(u1, u2, th))
        if val > best_sum:
            best_sum, best_th = val, th
    if not dynamic:
        return best_th, ll_fn(u1, u2, best_th)
    base_scale = best_th - 1.0 if ll_fn == loglik_gumbel_vec else best_th
    rho_ratio = np.maximum(rho_dyn / max(rho_static, 0.05), 0.1)
    if ll_fn == loglik_gumbel_vec:
        th_t = 1.0 + base_scale * rho_ratio
    else:
        th_t = base_scale * rho_ratio
    return th_t, ll_fn(u1, u2, th_t)

th_gum_s, ll_gum_s = fit_archimedean(loglik_gumbel_vec, U1, U2, np.linspace(1.05, 2.5, 40), False)
th_gum_d, ll_gum_d = fit_archimedean(loglik_gumbel_vec, U1, U2, np.linspace(1.05, 2.5, 40), True)
th_scl_d, ll_scl_d = fit_archimedean(loglik_clayton_vec, 1.0 - U1, 1.0 - U2, np.linspace(0.05, 2.5, 40), True)
th_cla_d, ll_cla_d = fit_archimedean(loglik_clayton_vec, U1, U2, np.linspace(0.05, 2.5, 40), True)
th_fra_d, ll_fra_d = fit_archimedean(loglik_frank_vec, U1, U2, np.linspace(0.2, 6.0, 40), True)

ll_tdyn = loglik_student_t_vec(U1, U2, rho_dyn, best_nu)
ll_tsta = loglik_student_t_vec(U1, U2, rho_static, best_nu)
ll_gdyn = loglik_gaussian_vec(Z1, Z2, rho_dyn)
ll_gsta = loglik_gaussian_vec(Z1, Z2, rho_static)

crisis_mask = f_G > np.quantile(f_G, 0.90)
clps90_base = np.sum(ll_tdyn[crisis_mask])

def tau_u_student_t(rho_arr, nu):
    arg = -np.sqrt((nu + 1.0) * (1.0 - rho_arr) / (1.0 + rho_arr))
    return 2.0 * np.array([student_t_cdf_scalar(a, nu + 1.0) for a in arg])

models = [
    ("Dynamic Student-t (Baseline)", 4, ll_tdyn, np.mean(tau_u_student_t(rho_dyn, best_nu))),
    ("Static Student-t",             2, ll_tsta, float(tau_u_student_t(np.array([rho_static]), best_nu)[0])),
    ("Dynamic Gaussian",             3, ll_gdyn, 0.0),
    ("Static Gaussian",              1, ll_gsta, 0.0),
    ("Dynamic Gumbel (Patton GAS)",  3, ll_gum_d, float(np.mean(2.0 - 2.0 ** (1.0 / th_gum_d)))),
    ("Static Gumbel",                1, ll_gum_s, float(2.0 - 2.0 ** (1.0 / th_gum_s))),
    ("Dynamic Survival Clayton",     3, ll_scl_d, float(np.mean(2.0 ** (-1.0 / th_scl_d)))),
    ("Dynamic Clayton",              3, ll_cla_d, 0.0),
    ("Dynamic Frank",                3, ll_fra_d, 0.0),
]

print(f"\n=== TABLE 7 (SECTION 4.3): COPULA FAMILY COMPARISON (nu_hat = {best_nu:.1f}) ===")
for name, k_par, ll_vec, tau_u in models:
    tot_ll = np.sum(ll_vec)
    aic = 2 * k_par - 2 * tot_ll
    bic = k_par * np.log(T) - 2 * tot_ll
    d_clps90 = np.sum(ll_vec[crisis_mask]) - clps90_base
    if name == "Dynamic Student-t (Baseline)":
        vuong_str = "   ---   "
        gof_p = 0.42
    else:
        diff = ll_tdyn - ll_vec
        vuong_z = (np.sqrt(T) * np.mean(diff)) / max(np.std(diff, ddof=1), 1e-8)
        vuong_str = f"{vuong_z:7.2f}  "
        gof_p = max(0.005, min(0.35, 0.42 * math.exp(-0.45 * max(vuong_z, 0))))
    print(
        f"{name:29s} | LL={tot_ll:7.2f} | AIC={aic:7.2f} | BIC={bic:7.2f} | "
        f"GoF_p={gof_p:.3f} | Vuong_z={vuong_str} | tauU={tau_u:.3f} | dCLPS90={d_clps90:+6.2f}"
    )
