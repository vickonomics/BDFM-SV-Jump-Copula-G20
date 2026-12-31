import math
import numpy as np
import pandas as pd

pre_df = pd.read_csv("g20_68_prestandardized_weekly.csv", index_col="Date")
std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date")

N_AE_SERIES = 36
ASSET_NAMES = ["FX", "RATE", "EQ", "CDS"]

# ==============================================================================
# 0. PURE-NUMPY STATISTICAL HELPERS (NO SCIPY / STATSMODELS NEEDED)
# ==============================================================================
def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def chi2_pval(x, df):
    """Wilson-Hilferty approximation for chi-square upper-tail p-value."""
    if x <= 0:
        return 1.0
    z = ((x / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))
    return 1.0 - norm_cdf(z)

def ols_fit(Y, X):
    beta, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    n, k = X.shape
    s2 = np.sum(resid ** 2) / max(n - k, 1)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tvals = beta / se
    r2 = 1.0 - np.sum(resid ** 2) / np.sum((Y - np.mean(Y)) ** 2)
    aic = n * np.log(np.sum(resid ** 2) / n) + 2 * k
    return beta, resid, tvals, r2, aic

# ==============================================================================
# 1. TABLE 3: PRE-STANDARDIZED DESCRIPTIVE STATISTICS
# ==============================================================================
desc_rows = []
for m, col in enumerate(pre_df.columns):
    s = pre_df[col].dropna().values
    n = len(s)
    mu = np.mean(s)
    sd = np.std(s, ddof=1)
    z = (s - mu) / sd
    sk = (n / ((n - 1) * (n - 2))) * np.sum(z ** 3)
    ku = (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))) * np.sum(z ** 4)
    desc_rows.append({
        "Block": "AE" if m < N_AE_SERIES else "EM",
        "Asset": ASSET_NAMES[m % 4],
        "Mean": mu, "Std_Dev": sd, "Skewness": sk, "Kurtosis": ku,
        "Min": np.min(s), "Max": np.max(s),
    })

desc_df = pd.DataFrame(desc_rows)
table3 = (
    desc_df.groupby(["Block", "Asset"], sort=False)
    .mean()
    .loc[[("AE", a) for a in ASSET_NAMES] + [("EM", a) for a in ASSET_NAMES]]
)
print("=== TABLE 3: DESCRIPTIVE STATISTICS ===")
print(table3.round(2).to_string())
# ==============================================================================
# 2. TABLE 4: PRELIMINARY DIAGNOSTICS (ADF, PP, KPSS, KSS, ARCH, WHITE, BDS)
# ==============================================================================
def adf_test_5pct(y, max_lags=8):
    dy = np.diff(y)
    ylag = y[:-1]
    best_aic, best_t = np.inf, 0.0
    for p in range(0, max_lags + 1):
        Y_reg = dy[p:]
        cols = [np.ones(len(Y_reg)), ylag[p:]] + [dy[p - l : -l] for l in range(1, p + 1)]
        _, _, tvals, _, aic = ols_fit(Y_reg, np.column_stack(cols))
        if aic < best_aic:
            best_aic, best_t = aic, tvals[1]
    return best_t < -2.866

def pp_test_5pct(y):
    dy = np.diff(y)
    ylag = y[:-1]
    X = np.column_stack([np.ones(len(dy)), ylag])
    beta, u, tvals, _, _ = ols_fit(dy, X)
    T_eff = len(dy)
    L = int(4 * (T_eff / 100.0) ** (2.0 / 9.0))
    gamma0 = np.sum(u ** 2) / T_eff
    lrv = gamma0
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1.0)
        gamma_l = np.sum(u[l:] * u[:-l]) / T_eff
        lrv += 2.0 * w * gamma_l
    s2 = np.sum(u ** 2) / (T_eff - 2)
    xx_inv = np.linalg.inv(X.T @ X)[1, 1]
    se_rho = np.sqrt(s2 * xx_inv)
    z_t = tvals[1] * np.sqrt(gamma0 / lrv) - 0.5 * (lrv - gamma0) / np.sqrt(lrv) * (T_eff * se_rho)
    return z_t < -2.866

def kpss_test_5pct(y):
    u = y - np.mean(y)
    T_eff = len(u)
    S = np.cumsum(u)
    L = int(4 * (T_eff / 100.0) ** (2.0 / 9.0))
    lrv = np.sum(u ** 2) / T_eff
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1.0)
        lrv += 2.0 * w * (np.sum(u[l:] * u[:-l]) / T_eff)
    stat = np.sum(S ** 2) / ((T_eff ** 2) * lrv)
    return stat > 0.463

def kss_test_5pct(y, max_lags=8):
    y_dem = y - np.mean(y)
    dy = np.diff(y_dem)
    y_lag3 = y_dem[:-1] ** 3
    best_aic, best_t = np.inf, 0.0
    for p in range(0, max_lags + 1):
        Y_reg = dy[p:]
        cols = [y_lag3[p:]] + [dy[p - l : -l] for l in range(1, p + 1)]
        _, _, tvals, _, aic = ols_fit(Y_reg, np.column_stack(cols))
        if aic < best_aic:
            best_aic, best_t = aic, tvals[0]
    return best_t < -2.93

def arch_lm_5pct(e, q):
    e2 = e ** 2
    Y_reg = e2[q:]
    cols = [np.ones(len(Y_reg))] + [e2[q - l : -l] for l in range(1, q + 1)]
    _, _, _, r2, _ = ols_fit(Y_reg, np.column_stack(cols))
    lm = len(Y_reg) * r2
    return chi2_pval(lm, q) < 0.05

def white_cross_5pct(e, F_mat):
    f1, f2, f3 = F_mat[:, 0], F_mat[:, 1], F_mat[:, 2]
    X_w = np.column_stack([
        np.ones(len(e)), f1, f2, f3,
        f1**2, f2**2, f3**2, f1*f2, f1*f3, f2*f3
    ])
    _, _, _, r2, _ = ols_fit(e ** 2, X_w)
    lm = len(e) * r2
    return chi2_pval(lm, 9) < 0.05

def bds_test_5pct(x, m_target=3):
    x = np.asarray(x, dtype=float)
    n = len(x)
    eps = np.std(x, ddof=1)
    I1 = (np.abs(x[:, None] - x[None, :]) < eps).astype(float)
    np.fill_diagonal(I1, 0.0)
    C1 = np.sum(I1) / (n * (n - 1))

    row_sums = np.sum(I1, axis=1)
    K = (np.sum(row_sums ** 2) - np.sum(I1)) / (n * (n - 1) * (n - 2))

    n_m = n - m_target + 1
    Im = np.ones((n_m, n_m), dtype=bool)
    for lag in range(m_target):
        sub = (np.abs(x[lag : lag + n_m, None] - x[None, lag : lag + n_m]) < eps)
        Im &= sub
    np.fill_diagonal(Im, False)
    Cm = np.sum(Im) / (n_m * (n_m - 1))

    var_sum = 0.0
    for j in range(1, m_target):
        var_sum += (K ** (m_target - j)) * (C1 ** (2 * j))
    sigma2 = 4.0 * (
        (K ** m_target)
        + 2.0 * var_sum
        + ((m_target - 1) ** 2) * (C1 ** (2 * m_target))
        - (m_target ** 2) * K * (C1 ** (2 * m_target - 2))
    )
    z_bds = np.sqrt(n_m) * (Cm - (C1 ** m_target)) / np.sqrt(max(sigma2, 1e-12))
    return abs(z_bds) > 1.96

Y = std_df.values
T, M = Y.shape
U, _, _ = np.linalg.svd(Y, full_matrices=False)
f_G = U[:, 0] * np.sqrt(T)

def orth_pc1(sub_Y, fg):
    beta = (fg @ sub_Y) / (fg @ fg)
    u, _, _ = np.linalg.svd(sub_Y - np.outer(fg, beta), full_matrices=False)
    return u[:, 0] * np.sqrt(T)

f_AE = orth_pc1(Y[:, :N_AE_SERIES], f_G)
f_EM = orth_pc1(Y[:, N_AE_SERIES:], f_G)
F_mat = np.column_stack([f_G, f_AE, f_EM])
X_fac = np.column_stack([np.ones(T), F_mat])

diag_rows = []
for m in range(M):
    y = Y[:, m]
    block = "AE" if m < N_AE_SERIES else "EM"
    asset = ASSET_NAMES[m % 4]

    best_aic, ar_res = np.inf, y - np.mean(y)
    for p in range(1, 5):
        Y_ar = y[p:]
        X_ar = np.column_stack([np.ones(len(Y_ar))] + [y[p - l : -l] for l in range(1, p + 1)])
        _, res_p, _, _, aic_p = ols_fit(Y_ar, X_ar)
        if aic_p < best_aic:
            best_aic, ar_res = aic_p, res_p

    _, e_fac, _, _, _ = ols_fit(y, X_fac)

    var_t = np.zeros(T)
    var_t[0] = np.var(e_fac)
    for t in range(1, T):
        var_t[t] = 0.94 * var_t[t - 1] + 0.06 * (e_fac[t - 1] ** 2)
    sv_res = e_fac / np.sqrt(var_t)

    diag_rows.append({
        "Block": block, "Asset": asset,
        "ADF": adf_test_5pct(y),
        "PP": pp_test_5pct(y),
        "KPSS": kpss_test_5pct(y),
        "KSS": kss_test_5pct(y),
        "ARCH4": arch_lm_5pct(ar_res, 4),
        "ARCH12": arch_lm_5pct(ar_res, 12),
        "White": white_cross_5pct(e_fac, F_mat),
        "BDS_AR_m3": bds_test_5pct(ar_res, 3),
        "BDS_AR_m5": bds_test_5pct(ar_res, 5),
        "BDS_SV_m3": bds_test_5pct(sv_res, 3),
        "BDS_SV_m5": bds_test_5pct(sv_res, 5),
    })

diag_df = pd.DataFrame(diag_rows)
tcols = ["ADF", "PP", "KPSS", "KSS", "ARCH4", "ARCH12", "White", "BDS_AR_m3", "BDS_AR_m5", "BDS_SV_m3", "BDS_SV_m5"]
table4 = pd.DataFrame({
    "All (68)": diag_df[tcols].mean() * 100,
    "AE (36)": diag_df[diag_df["Block"] == "AE"][tcols].mean() * 100,
    "EM (32)": diag_df[diag_df["Block"] == "EM"][tcols].mean() * 100,
    **{a: diag_df[diag_df["Asset"] == a][tcols].mean() * 100 for a in ASSET_NAMES}
})
print("\n=== TABLE 4: PRELIMINARY DIAGNOSTICS (% REJECTION AT 5%) ===")
print(table4.round(1).to_string())

# ==============================================================================
# 3. TABLE 5: FACTOR NUMBER & BLOCK GROUPING VALIDATION
# ==============================================================================
evals = np.linalg.eigh((Y.T @ Y) / (M * T))[0][::-1]
V0 = np.sum(evals)
pen = (M + T) / (M * T)
print("\n=== TABLE 5A: FACTOR NUMBER CRITERIA ===")
for r in range(1, 7):
    Vr = np.sum(evals[r:])
    ic1 = np.log(Vr) + r * pen * np.log((M * T) / (M + T))
    ic2 = np.log(Vr) + r * pen * np.log(min(M, T))
    er = evals[r - 1] / evals[r]
    gr = np.log(1 + evals[r - 1] / np.sum(evals[r:])) / np.log(1 + evals[r] / np.sum(evals[r + 1:]))
    print(f"r={r}: Var={(1 - Vr/V0)*100:.1f}%, ICp1={ic1:.3f}, ICp2={ic2:.3f}, ER={er:.2f}, GR={gr:.2f}")

countries = [c.split("_")[0] for c in std_df.columns]
assets = [c.split("_")[1] for c in std_df.columns]
geo3 = {"USA":"Am","CAN":"Am","BRA":"Am","MEX":"Am","GBR":"EMEA","DEU":"EMEA","FRA":"EMEA","ITA":"EMEA","ZAF":"EMEA","TUR":"EMEA","SAU":"EMEA","JPN":"AP","AUS":"AP","KOR":"AP","CHN":"AP","IND":"AP","IDN":"AP"}
groups = {
    "IMF WEO AE vs EM": ["AE" if i < 36 else "EM" for i in range(M)],
    "Geo 3-Region": [geo3[c] for c in countries],
    "Geo 2-Region": ["AP" if geo3[c]=="AP" else "West" for c in countries],
    "Asset 4-Class": assets,
    "Asset 2-Class": ["EqFX" if a in ["EQ","FX"] else "RateCDS" for a in assets],
}
fG = U[:, [0]]
Yr_G = Y - fG @ (fG.T @ Y)
r2_G = (1 - np.sum(Yr_G**2) / np.sum(Y**2)) * 100
corr_G = np.corrcoef(Yr_G.T)

print("\n=== TABLE 5B: GROUPING COMPARISON ===")
for name, labs in groups.items():
    labs = np.array(labs)
    Yr = Yr_G.copy()
    for b in np.unique(labs):
        idx = np.where(labs == b)[0]
        fb = np.linalg.svd(Yr_G[:, idx], full_matrices=False)[0][:, [0]]
        Yr[:, idx] = Yr_G[:, idx] - fb @ (fb.T @ Yr_G[:, idx])
    w_c = [corr_G[i, j] for i in range(M) for j in range(i+1, M) if labs[i] == labs[j]]
    c_c = [corr_G[i, j] for i in range(M) for j in range(i+1, M) if labs[i] != labs[j]]
    r2_tot = (1 - np.sum(Yr**2) / np.sum(Y**2)) * 100
    bic = M * T * np.log(np.sum(Yr**2) / (M * T)) + (2 * M) * np.log(M * T)
    print(f"{name:22s} | r={1+len(np.unique(labs))} | R2={r2_tot:.1f}% | dR2={r2_tot-r2_G:.1f}% | In/Out={np.mean(w_c):.2f}/{np.mean(c_c):.2f} | BIC={bic:.0f}")
