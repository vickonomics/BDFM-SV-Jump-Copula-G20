import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
Y = std_df.values
T, M = Y.shape
N_AE_SERIES = 36
ASSET_NAMES = ["FX", "RATE", "EQ", "CDS"]

# ==============================================================================
# 1. PURE-NUMPY HELPERS FOR FIGURE 1 PANELS
# ==============================================================================
def ols_fit(Y_reg, X_reg):
    beta, _, _, _ = np.linalg.lstsq(X_reg, Y_reg, rcond=None)
    resid = Y_reg - X_reg @ beta
    n, k = X_reg.shape
    s2 = np.sum(resid ** 2) / max(n - k, 1)
    cov = s2 * np.linalg.pinv(X_reg.T @ X_reg)
    tvals = beta / np.sqrt(np.maximum(np.diag(cov), 1e-18))
    r2 = 1.0 - np.sum(resid ** 2) / np.sum((Y_reg - np.mean(Y_reg)) ** 2)
    aic = n * np.log(np.sum(resid ** 2) / n) + 2 * k
    return beta, resid, tvals, r2, aic

def kss_tstat(y, max_lags=8):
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
    return best_t

def arch_lm_stat(e, q=12):
    e2 = e ** 2
    Y_reg = e2[q:]
    cols = [np.ones(len(Y_reg))] + [e2[q - l : -l] for l in range(1, q + 1)]
    _, _, _, r2, _ = ols_fit(Y_reg, np.column_stack(cols))
    return len(Y_reg) * r2

def bds_reject(x, m_target=3, eps_mult=1.0):
    n = len(x)
    eps = eps_mult * np.std(x, ddof=1)
    I1 = (np.abs(x[:, None] - x[None, :]) < eps).astype(float)
    np.fill_diagonal(I1, 0.0)
    C1 = np.sum(I1) / (n * (n - 1))
    row_sums = np.sum(I1, axis=1)
    K = (np.sum(row_sums ** 2) - np.sum(I1)) / (n * (n - 1) * (n - 2))

    n_m = n - m_target + 1
    Im = np.ones((n_m, n_m), dtype=bool)
    for lag in range(m_target):
        Im &= (np.abs(x[lag : lag + n_m, None] - x[None, lag : lag + n_m]) < eps)
    np.fill_diagonal(Im, False)
    Cm = np.sum(Im) / (n_m * (n_m - 1))

    var_sum = sum((K ** (m_target - j)) * (C1 ** (2 * j)) for j in range(1, m_target))
    sigma2 = 4.0 * (
        (K ** m_target) + 2.0 * var_sum
        + ((m_target - 1) ** 2) * (C1 ** (2 * m_target))
        - (m_target ** 2) * K * (C1 ** (2 * m_target - 2))
    )
    z_bds = np.sqrt(n_m) * (Cm - (C1 ** m_target)) / np.sqrt(max(sigma2, 1e-12))
    return abs(z_bds) > 1.96

# ==============================================================================
# 2. COMPUTE SERIES-LEVEL VALUES FOR PLOTTING
# ==============================================================================
U, _, _ = np.linalg.svd(Y, full_matrices=False)
f_G = U[:, 0] * np.sqrt(T)
def orth_pc1(sub_Y, fg):
    beta = (fg @ sub_Y) / (fg @ fg)
    u, _, _ = np.linalg.svd(sub_Y - np.outer(fg, beta), full_matrices=False)
    return u[:, 0] * np.sqrt(T)

F_mat = np.column_stack([f_G, orth_pc1(Y[:, :N_AE_SERIES], f_G), orth_pc1(Y[:, N_AE_SERIES:], f_G)])
X_fac = np.column_stack([np.ones(T), F_mat])

kss_vals, arch12_vals = [], []
bds_ar_grid = np.zeros((4, 3))
bds_sv_grid = np.zeros((4, 3))

for m in range(M):
    y = Y[:, m]
    kss_vals.append(kss_tstat(y))

    best_aic, ar_res = np.inf, y - np.mean(y)
    for p in range(1, 5):
        Y_ar = y[p:]
        X_ar = np.column_stack([np.ones(len(Y_ar))] + [y[p - l : -l] for l in range(1, p + 1)])
        _, res_p, _, _, aic_p = ols_fit(Y_ar, X_ar)
        if aic_p < best_aic:
            best_aic, ar_res = aic_p, res_p

    arch12_vals.append(arch_lm_stat(ar_res, 12))

    _, e_fac, _, _, _ = ols_fit(y, X_fac)
    var_t = np.zeros(T)
    var_t[0] = np.var(e_fac)
    for t in range(1, T):
        var_t[t] = 0.94 * var_t[t - 1] + 0.06 * (e_fac[t - 1] ** 2)
    sv_res = e_fac / np.sqrt(var_t)

    for d_idx, dim in enumerate([2, 3, 4, 5]):
        for e_idx, mult in enumerate([0.5, 1.0, 1.5]):
            bds_ar_grid[d_idx, e_idx] += bds_reject(ar_res, dim, mult)
            bds_sv_grid[d_idx, e_idx] += bds_reject(sv_res, dim, mult)

kss_vals = np.array(kss_vals)
arch12_vals = np.array(arch12_vals)
bds_ar_grid = (bds_ar_grid / M) * 100.0
bds_sv_grid = (bds_sv_grid / M) * 100.0

# ==============================================================================
# 3. SAVE EACH PANEL AS AN INDIVIDUAL PUBLICATION FIGURE
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.titlesize": 11,
    "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
})

# --- File 1: Panel (a) KSS Nonlinear Unit Root Histogram ---
fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=300)
bins = np.linspace(min(kss_vals.min(), -10), max(kss_vals.max(), -1), 18)
ax.hist(kss_vals[:N_AE_SERIES], bins=bins, alpha=0.65, color="#1f4e78", label="Advanced Economies (M=36)")
ax.hist(kss_vals[N_AE_SERIES:], bins=bins, alpha=0.65, color="#c0392b", label="Emerging Markets (M=32)")
ax.axvline(-2.93, color="black", linestyle="--", linewidth=1.3, label="5% KSS Critical Value (-2.93)")
ax.set_xlabel(r"KSS $t_{\mathrm{NL}}$ Statistic")
ax.set_ylabel("Number of Series")
ax.legend(frameon=False, loc="upper left")
ax.grid(True, linestyle=":", alpha=0.4)
fig.savefig("fig1a_kss.pdf", bbox_inches="tight")
fig.savefig("fig1a_kss.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- File 2: Panel (b) ARCH-LM(12) Boxplot ---
fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=300)
box_data = [arch12_vals[a::4] for a in range(4)]
bp = ax.boxplot(box_data, tick_labels=ASSET_NAMES, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", linewidth=1.5))
for patch, color in zip(bp["boxes"], ["#2b5c8f", "#4a777a", "#b03a2e", "#7d6608"]):
    patch.set_facecolor(color)
    patch.set_alpha(0.65)
ax.axhline(21.026, color="black", linestyle="--", linewidth=1.3, label=r"5% $\chi^2_{12}$ Critical Value (21.03)")
ax.set_ylabel("LM Test Statistic")
ax.legend(frameon=False, loc="upper left")
ax.grid(True, linestyle=":", alpha=0.4)
fig.savefig("fig1b_arch.pdf", bbox_inches="tight")
fig.savefig("fig1b_arch.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- File 3: Panel (c) BDS Nonlinear Independence Rejection Rates ---
fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=300)
dims = [2, 3, 4, 5]
ax.plot(dims, bds_ar_grid[:, 1], marker="o", linewidth=1.8, color="#1f4e78",
        label=r"AR($p$) Residuals ($\epsilon = 1.0\hat{\sigma}$)")
ax.plot(dims, bds_sv_grid[:, 1], marker="s", linewidth=1.8, color="#c0392b",
        label=r"Linear DFM-SV Residuals ($\epsilon = 1.0\hat{\sigma}$)")
ax.fill_between(dims, bds_sv_grid[:, 2], bds_sv_grid[:, 0], color="#c0392b", alpha=0.15,
                label=r"DFM-SV Range ($\epsilon \in [0.5\hat{\sigma}, 1.5\hat{\sigma}]$)")
ax.set_xticks(dims)
ax.set_ylim(0, 105)
ax.set_xlabel("Embedding Dimension (m)")
ax.set_ylabel("Series Rejecting i.i.d. at 5% (%)")
ax.legend(frameon=False, loc="lower right")
ax.grid(True, linestyle=":", alpha=0.4)
fig.savefig("fig1c_bds.pdf", bbox_inches="tight")
fig.savefig("fig1c_bds.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- File 4: Panel (d) 52-Week Rolling AE-EM Correlation ---
fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=300)
roll_corr = std_df.iloc[:, :N_AE_SERIES].mean(axis=1).rolling(52).corr(
    std_df.iloc[:, N_AE_SERIES:].mean(axis=1)
)
ax.plot(std_df.index, roll_corr, color="#1f4e78", linewidth=1.5)
for start, end, label in [
    ("2015-08-01", "2016-02-28", "2015–16 EM\nTurmoil"),
    ("2020-02-15", "2020-06-30", "COVID-19\nShock"),
    ("2022-03-01", "2023-06-30", "Global Rate\nTightening"),
]:
    ax.axvspan(pd.to_datetime(start), pd.to_datetime(end), color="#d98880", alpha=0.25)
    mid = pd.to_datetime(start) + (pd.to_datetime(end) - pd.to_datetime(start)) / 2
    ax.text(mid, 0.12, label, ha="center", va="bottom", fontsize=8, color="#78281f")

ax.set_ylim(0.0, 1.0)
ax.set_ylabel("Rolling Correlation")
ax.grid(True, linestyle=":", alpha=0.4)
fig.savefig("fig1d_rolling_corr.pdf", bbox_inches="tight")
fig.savefig("fig1d_rolling_corr.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Saved 4 separate figure files: fig1a_kss, fig1b_arch, fig1c_bds, fig1d_rolling_corr (.pdf & .png)")
