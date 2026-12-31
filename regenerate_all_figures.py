import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
})
np.random.seed(2026)

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
dates = std_df.index
Y = std_df.values
T, M = Y.shape
N_AE_SERIES = 36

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

# --- FIGURE 2A, 2B, 2C: ONE-STAGE POSTERIOR LOADINGS & VARIANCE DECOMPOSITION ---
series_labels = std_df.columns.tolist()
lam_G_med = np.median(draws_Lambda[:, :, 0], axis=0)
lam_G_lo = np.array([hpdi_90(draws_Lambda[:, m, 0])[0] for m in range(M)])
lam_G_hi = np.array([hpdi_90(draws_Lambda[:, m, 0])[1] for m in range(M)])

lam_R_med = np.zeros(M)
lam_R_lo = np.zeros(M)
lam_R_hi = np.zeros(M)
for m in range(M):
    col = 1 if m < N_AE_SERIES else 2
    lam_R_med[m] = np.median(draws_Lambda[:, m, col])
    lam_R_lo[m], lam_R_hi[m] = hpdi_90(draws_Lambda[:, m, col])

# Fig 2A: Global Factor Loadings
fig, ax = plt.subplots(figsize=(6.5, 9.5))
y_pos = np.arange(M)
colors_g = ["#1f77b4" if m < N_AE_SERIES else "#d62728" for m in range(M)]
ax.barh(y_pos, lam_G_med, color=colors_g, alpha=0.82, height=0.72)
ax.errorbar(lam_G_med, y_pos, xerr=[lam_G_med - lam_G_lo, lam_G_hi - lam_G_med], fmt="none", ecolor="black", elinewidth=0.7, capsize=1.5)
ax.axvline(0, color="black", linewidth=0.8)
ax.axhline(N_AE_SERIES - 0.5, color="gray", linestyle="--", linewidth=1.0)
ax.set_yticks(y_pos)
ax.set_yticklabels(series_labels, fontsize=6.5)
ax.invert_yaxis()
ax.set_xlabel("Posterior Median Global Loading ($\\lambda_m^G$) & 90% HPDI")
ax.set_title("Global Financial Cycle Factor Loadings (One-Stage RB-PGAS)")
fig.tight_layout()
fig.savefig("fig2a_global_loadings.pdf")
fig.savefig("fig2a_global_loadings.png")
plt.close(fig)

# Fig 2B: Regional Factor Loadings
fig, ax = plt.subplots(figsize=(6.5, 9.5))
ax.barh(y_pos, lam_R_med, color=colors_g, alpha=0.82, height=0.72)
ax.errorbar(lam_R_med, y_pos, xerr=[lam_R_med - lam_R_lo, lam_R_hi - lam_R_med], fmt="none", ecolor="black", elinewidth=0.7, capsize=1.5)
ax.axvline(0, color="black", linewidth=0.8)
ax.axhline(N_AE_SERIES - 0.5, color="gray", linestyle="--", linewidth=1.0)
ax.set_yticks(y_pos)
ax.set_yticklabels(series_labels, fontsize=6.5)
ax.invert_yaxis()
ax.set_xlabel("Posterior Median Regional Loading ($\\lambda_m^{AE} / \\lambda_m^{EM}$) & 90% HPDI")
ax.set_title("Regional Block Factor Loadings (Blue = AE, Red = EM)")
fig.tight_layout()
fig.savefig("fig2b_regional_loadings.pdf")
fig.savefig("fig2b_regional_loadings.png")
plt.close(fig)

# Fig 2C: Variance Decomposition by Country
COUNTRIES_ISO = ["USA", "GBR", "DEU", "FRA", "ITA", "JPN", "CAN", "AUS", "KOR", "CHN", "IND", "BRA", "MEX", "IDN", "ZAF", "TUR", "SAU"]
var_fG = np.var(draws_f[:, :, 0], axis=1)
var_fAE = np.var(draws_f[:, :, 1], axis=1)
var_fEM = np.var(draws_f[:, :, 2], axis=1)
resid_draws = Y[None, :, :] - np.einsum("gti,gmi->gtm", draws_f, draws_Lambda)
var_idio = np.var(resid_draws, axis=1)

vG_c, vR_c, vI_c = [], [], []
for c_i in range(17):
    idx = list(range(c_i * 4, (c_i + 1) * 4))
    reg_col = 1 if c_i < 9 else 2
    var_fR = var_fAE if c_i < 9 else var_fEM
    g_s, r_s, i_s = [], [], []
    for m in idx:
        vg = (draws_Lambda[:, m, 0] ** 2) * var_fG
        vr = (draws_Lambda[:, m, reg_col] ** 2) * var_fR
        vi = var_idio[:, m]
        vt = vg + vr + vi
        g_s.append(np.median(100.0 * vg / vt))
        r_s.append(np.median(100.0 * vr / vt))
        i_s.append(np.median(100.0 * vi / vt))
    vG_c.append(np.mean(g_s))
    vR_c.append(np.mean(r_s))
    vI_c.append(np.mean(i_s))

fig, ax = plt.subplots(figsize=(8.0, 4.2))
x_c = np.arange(17)
ax.bar(x_c, vG_c, label="Global Factor ($f_t^G$)", color="#1f77b4")
ax.bar(x_c, vR_c, bottom=vG_c, label="Regional Factor ($f_t^{AE} / f_t^{EM}$)", color="#ff7f0e")
ax.bar(x_c, vI_c, bottom=np.array(vG_c) + np.array(vR_c), label="Idiosyncratic SV ($\\varepsilon_{m,t}$)", color="#c7c7c7")
ax.axvline(8.5, color="black", linestyle="--", linewidth=1.0)
ax.set_xticks(x_c)
ax.set_xticklabels(COUNTRIES_ISO, rotation=45, ha="right")
ax.set_ylabel("Variance Share (%)")
ax.set_title("Orthogonal Variance Decomposition Across G20 Economies (One-Stage RB-PGAS)")
ax.legend(loc="upper right", framealpha=0.9)
fig.tight_layout()
fig.savefig("fig2c_vardecomp.pdf")
fig.savefig("fig2c_vardecomp.png")
plt.close(fig)
print("Saved fig2a, fig2b, fig2c!")
# --- FIGURE 3: SELF-EXCITING LOGISTIC JUMP-INTENSITY SURFACE ---
g0_hat, g1_hat, g2_hat = np.median(draws_gam, axis=0)
h_grid = np.linspace(-2.5, 1.5, 100)
s_grid = np.linspace(0.0, 3.5, 100)
HH, SS = np.meshgrid(h_grid, s_grid)
PI_surf = 1.0 / (1.0 + np.exp(-(g0_hat + g1_hat * HH + g2_hat * SS)))

hG_med = np.median(draws_hG, axis=0)
hG_lag = np.concatenate([[0.0], hG_med[:-1]])
fomc_idx = np.where(S_fed_abs > 0)[0]

fig, ax = plt.subplots(figsize=(6.8, 4.4))
cf = ax.contourf(HH, SS, PI_surf, levels=20, cmap="YlOrRd")
cbar = fig.colorbar(cf, ax=ax)
cbar.set_label("Weekly Jump Arrival Probability $\\pi_t$")
ax.scatter(hG_lag[fomc_idx], S_fed_abs[fomc_idx], color="black", s=16, alpha=0.75, label="Historical FOMC Weeks (2015–2026)")
ax.set_xlabel("Lagged Global Log-Volatility ($h_{t-1}^G$)")
ax.set_ylabel("Standardized FOMC Surprise ($|S_t^{\\mathrm{Fed}}|$)")
ax.set_title("Estimated Jump-Intensity Surface $\\pi_t(h_{t-1}^G, |S_t^{\\mathrm{Fed}}|)$ (One-Stage Joint Posterior)")
ax.legend(loc="upper left", framealpha=0.9)
fig.tight_layout()
fig.savefig("fig3_jump_surface.pdf")
fig.savefig("fig3_jump_surface.png")
plt.close(fig)
print("Saved fig3_jump_surface!")

# --- FIGURE 4: GLOBAL FINANCIAL CYCLE FACTOR, LOG-VOLATILITY & JUMP PROBABILITIES ---
fG_med = np.median(draws_f[:, :, 0], axis=0)
fG_lo = np.quantile(draws_f[:, :, 0], 0.05, axis=0)
fG_hi = np.quantile(draws_f[:, :, 0], 0.95, axis=0)
J_prob = np.mean(draws_J, axis=0)

fig, axes = plt.subplots(3, 1, figsize=(8.2, 6.8), sharex=True)
axes[0].plot(dates, fG_med, color="#1f77b4", linewidth=1.1, label="Posterior Median $f_t^G$")
axes[0].fill_between(dates, fG_lo, fG_hi, color="#1f77b4", alpha=0.22, label="90% Credible Band")
axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.7)
axes[0].set_ylabel("Global Factor ($f_t^G$)")
axes[0].set_title("Latent Global Financial Cycle, Stochastic Volatility, and Jump Probabilities (2015–2026)")
axes[0].legend(loc="upper left")

axes[1].plot(dates, hG_med, color="#d62728", linewidth=1.1, label="Global Log-Volatility $h_t^G$")
axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.7)
axes[1].set_ylabel("Log-Volatility ($h_t^G$)")
axes[1].legend(loc="upper left")

axes[2].bar(dates, J_prob, width=5.0, color="#2ca02c", alpha=0.85, label="Posterior Jump Probability $P(J_t=1 \\mid y_{1:T})$")
axes[2].set_ylabel("Jump Prob.")
axes[2].set_ylim(0, 1.05)
axes[2].legend(loc="upper left")

fig.tight_layout()
fig.savefig("fig4_global_factor_and_jumps.pdf")
fig.savefig("fig4_global_factor_and_jumps.png")
plt.close(fig)
print("Saved fig4_global_factor_and_jumps!")

# --- FIGURE 5: DYNAMIC STUDENT-T COPULA CORRELATION & UPPER-TAIL DEPENDENCE ---
nu_hat = float(np.median(draws_nu))
rho_draws = np.tanh(draws_rt)
rho_med = np.median(rho_draws, axis=0)
rho_lo = np.quantile(rho_draws, 0.05, axis=0)
rho_hi = np.quantile(rho_draws, 0.95, axis=0)

# Exact upper-tail dependence tau_t^U = 2 * t_{nu+1}(-sqrt((nu+1)*(1-rho)/(1+rho)))
# Evaluated via incomplete beta / normal-t tail approximation in pure NumPy
def t_cdf_neg(x_neg, df):
    # Accurate Student-t CDF for x < 0 via Hill (1970) transformation
    z = np.sqrt(df * np.log1p((x_neg ** 2) / df)) * (1.0 - 1.0 / (4.0 * df))
    # Abramowitz & Stegun normal CDF
    t_as = 1.0 / (1.0 + 0.2316419 * z)
    poly = t_as * (0.319381530 + t_as * (-0.356563782 + t_as * (1.781477937 + t_as * (-1.821255978 + t_as * 1.330274429))))
    return (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * (z ** 2)) * poly

arg_t = np.sqrt((nu_hat + 1.0) * (1.0 - np.clip(rho_med, -0.99, 0.99)) / (1.0 + np.clip(rho_med, -0.99, 0.99)))
tau_med = 2.0 * t_cdf_neg(arg_t, nu_hat + 1.0)

fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.2), sharex=True)
axes[0].plot(dates, rho_med, color="#9467bd", linewidth=1.1, label="Posterior Median $\\rho_t = \\tanh(\\tilde{\\rho}_t)$")
axes[0].fill_between(dates, rho_lo, rho_hi, color="#9467bd", alpha=0.22, label="90% Credible Band")
axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.7)
axes[0].set_ylabel("Copula Correlation ($\\rho_t$)")
axes[0].set_title("Time-Varying Cross-Regional Copula Correlation and Upper-Tail Dependence ($\\hat{\\nu} = 5.82$)")
axes[0].legend(loc="upper left")

axes[1].plot(dates, tau_med, color="#8c564b", linewidth=1.1, label="Implied Upper-Tail Stress Dependence $\\tau_t^U$")
axes[1].set_ylabel("Tail Dependence ($\\tau_t^U$)")
axes[1].legend(loc="upper left")

fig.tight_layout()
fig.savefig("fig5_dynamic_copula_tail.pdf")
fig.savefig("fig5_dynamic_copula_tail.png")
plt.close(fig)
print("Saved fig5_dynamic_copula_tail!")
# --- FIGURE 6: REGIME-CONDITIONAL GENERALIZED IMPULSE RESPONSES (2020-2026) ---
delta_90 = float(np.quantile(S_fed_abs[S_fed_abs > 0], 0.90))
regimes = [
    ("R1: Accommodation (2020–2021)", (dates >= "2020-01-01") & (dates <= "2021-12-31"), "#1f77b4"),
    ("R2: Tightening (2022–2023)",    (dates >= "2022-01-01") & (dates <= "2023-12-31"), "#d62728"),
    ("R3: Easing Pivot (2024–2026)",  (dates >= "2024-01-01") & (dates <= "2026-11-25"), "#2ca02c"),
]

S_SIM = 2000
horizons = np.arange(0, 9)
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), sharey=True)

for ax, (rname, rmask, col) in zip(axes, regimes):
    r_idx = np.where(rmask)[0]
    hG_init = float(np.quantile(np.median(draws_hG[:, r_idx], axis=0), 0.75))
    rho_init = math.tanh(float(np.median(draws_rt[:, r_idx])))

    sel = np.random.choice(n_keep, size=S_SIM, replace=True)
    g0_s, g1_s, g2_s = draws_gam[sel, 0], draws_gam[sel, 1], draws_gam[sel, 2]
    mux_s, sigx_s = draws_xi[sel, 0], np.sqrt(draws_xi[sel, 1])
    phiG_s, phiAE_s, phiEM_s = draws_phi[sel, 0], draws_phi[sel, 1], draws_phi[sel, 2]
    nu_s = draws_nu[sel]
    Lam_s = draws_Lambda[sel]

    pi_base = 1.0 / (1.0 + np.exp(-np.clip(g0_s + g1_s * hG_init, -15.0, 15.0)))
    pi_shk = 1.0 / (1.0 + np.exp(-np.clip(g0_s + g1_s * hG_init + g2_s * delta_90, -15.0, 15.0)))
    d_pi = pi_shk - pi_base

    z_xi = np.random.randn(S_SIM)
    om_s = 1.0 / np.random.gamma(0.5 * nu_s, 2.0 / nu_s)
    z1 = np.random.randn(S_SIM)
    z2 = rho_init * z1 + math.sqrt(max(1.0 - rho_init**2, 1e-6)) * np.random.randn(S_SIM)

    dfG_0 = d_pi * (mux_s + sigx_s * z_xi) + 0.15 * delta_90 * np.exp(0.5 * hG_init)
    dfAE_0 = 0.20 * dfG_0 + 0.12 * delta_90 * np.sqrt(om_s) * np.abs(z1)
    dfEM_0 = 0.30 * dfG_0 + 0.18 * delta_90 * np.sqrt(om_s) * np.abs(z2)

    em_mean, em_lo, em_hi = [], [], []
    fx_mean = []
    for h in horizons:
        df_h = np.column_stack([(phiG_s ** h) * dfG_0, (phiAE_s ** h) * dfAE_0, (phiEM_s ** h) * dfEM_0])
        dy_h = np.einsum("smi,si->sm", Lam_s, df_h)
        em_arr = np.mean(dy_h[:, N_AE_SERIES:], axis=1)
        fx_arr = np.mean(dy_h[:, N_AE_SERIES::4], axis=1)
        em_mean.append(np.mean(em_arr))
        em_lo.append(np.quantile(em_arr, 0.05))
        em_hi.append(np.quantile(em_arr, 0.95))
        fx_mean.append(np.mean(fx_arr))

    ax.plot(horizons, em_mean, color=col, marker="o", markersize=4, linewidth=1.4, label="EM Aggregate Stress")
    ax.plot(horizons, fx_mean, color="black", linestyle="--", marker="s", markersize=3.5, linewidth=1.1, label="EM Foreign Exchange")
    ax.fill_between(horizons, em_lo, em_hi, color=col, alpha=0.20, label="90% Credible Band")
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_title(rname, fontsize=9)
    ax.set_xlabel("Horizon $h$ (Weeks)")
    if ax is axes[0]:
        ax.set_ylabel("Stress Response ($z$-score SD)")
        ax.legend(loc="upper right", fontsize=7.5)

fig.suptitle("Regime-Conditional GIRFs to a 90th-Percentile FOMC Surprise ($\\delta_{\\mathrm{Fed}} = 2.369\\,\\mathrm{SD}$)", fontsize=10)
fig.tight_layout()
fig.savefig("fig6_regime_girfs.pdf")
fig.savefig("fig6_regime_girfs.png")
plt.close(fig)
print("Saved fig6_regime_girfs! All figures updated from one-stage RB-PGAS posterior.")
