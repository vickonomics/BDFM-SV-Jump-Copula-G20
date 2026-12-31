import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
})

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
dates = std_df.index

post = np.load("full_joint_rbpgas_posterior.npz")
draws_rt = post["draws_rt"]
draws_nu = post["draws_nu"]

nu_hat = float(np.median(draws_nu))
rho_draws = np.tanh(draws_rt)
rho_med = np.median(rho_draws, axis=0)
rho_lo = np.quantile(rho_draws, 0.05, axis=0)
rho_hi = np.quantile(rho_draws, 0.95, axis=0)

def t_cdf_neg(x_neg, df):
    z = np.sqrt(df * np.log1p((x_neg ** 2) / df)) * (1.0 - 1.0 / (4.0 * df))
    t_as = 1.0 / (1.0 + 0.2316419 * z)
    poly = t_as * (0.319381530 + t_as * (-0.356563782 + t_as * (1.781477937 + t_as * (-1.821255978 + t_as * 1.330274429))))
    return (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * (z ** 2)) * poly

arg_t = np.sqrt((nu_hat + 1.0) * (1.0 - np.clip(rho_med, -0.99, 0.99)) / (1.0 + np.clip(rho_med, -0.99, 0.99)))
tau_med = 2.0 * t_cdf_neg(arg_t, nu_hat + 1.0)
arg_lo = np.sqrt((nu_hat + 1.0) * (1.0 - np.clip(rho_lo, -0.99, 0.99)) / (1.0 + np.clip(rho_lo, -0.99, 0.99)))
arg_hi = np.sqrt((nu_hat + 1.0) * (1.0 - np.clip(rho_hi, -0.99, 0.99)) / (1.0 + np.clip(rho_hi, -0.99, 0.99)))
tau_lo = 2.0 * t_cdf_neg(arg_lo, nu_hat + 1.0)
tau_hi = 2.0 * t_cdf_neg(arg_hi, nu_hat + 1.0)

# Regime masks and summary statistics
r1 = (dates >= "2020-01-01") & (dates <= "2021-12-31")
r2 = (dates >= "2022-01-01") & (dates <= "2023-12-31")
r3 = (dates >= "2024-01-01") & (dates <= "2026-11-25")

rho_r1, rho_r2, rho_r3 = float(np.mean(rho_med[r1])), float(np.mean(rho_med[r2])), float(np.mean(rho_med[r3]))
tau_r1, tau_r2, tau_r3 = float(np.mean(tau_med[r1])), float(np.mean(tau_med[r2])), float(np.mean(tau_med[r3]))
print(f"Regime Mean rho_t: R1={rho_r1:+.3f}, R2={rho_r2:+.3f}, R3={rho_r3:+.3f}")
print(f"Regime Mean tau_U: R1={tau_r1:.4f}, R2={tau_r2:.4f}, R3={tau_r3:.4f}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 5.8), sharex=True, gridspec_kw={"hspace": 0.25})

# Regime background shading on both panels
spans = [
    ("2020-01-01", "2021-12-31", "#1f77b4", "$\\mathcal{R}_1$: Accomm."),
    ("2022-01-01", "2023-12-31", "#d62728", "$\\mathcal{R}_2$: Tightening"),
    ("2024-01-01", "2026-11-25", "#2ca02c", "$\\mathcal{R}_3$: Pivot"),
]
for s0, s1, c, lbl in spans:
    ax1.axvspan(pd.Timestamp(s0), pd.Timestamp(s1), color=c, alpha=0.09)
    ax2.axvspan(pd.Timestamp(s0), pd.Timestamp(s1), color=c, alpha=0.09)

# Top Panel: Dynamic Copula Correlation rho_t with tight y-limits & regime annotations
ax1.plot(dates, rho_med, color="#6a3d9a", linewidth=1.35, label="Posterior Median $\\rho_t = \\tanh(\\tilde{\\rho}_t)$")
ax1.fill_between(dates, rho_lo, rho_hi, color="#6a3d9a", alpha=0.22, label="90% Credible Band")
ax1.axhline(float(np.mean(rho_med)), color="black", linestyle="--", linewidth=0.9, label=f"Sample Mean ($\\bar{{\\rho}} = {np.mean(rho_med):+.2f}$)")
y_min = max(-1.0, float(np.min(rho_lo)) - 0.03)
y_max = min(1.0, float(np.max(rho_hi)) + 0.05)
ax1.set_ylim(y_min, y_max)
for s0, s1, c, lbl in spans:
    mid_t = pd.Timestamp(s0) + (pd.Timestamp(s1) - pd.Timestamp(s0)) / 2
    ax1.text(mid_t, y_max - 0.015 * (y_max - y_min), lbl, ha="center", va="top", fontsize=8, fontweight="bold", color=c)
ax1.grid(axis="y", linestyle=":", alpha=0.5)
ax1.set_ylabel("Copula Correlation ($\\rho_t$)")
ax1.set_title("Panel A: Time-Varying AE–EM Student-$t$ Copula Correlation ($\\rho_t = \\tanh(\\tilde{\\rho}_t)$)", fontweight="bold")
ax1.legend(loc="lower left", fontsize=8, framealpha=0.92)

# Bottom Panel: Implied Upper-Tail Dependence tau_t^U
ax2.plot(dates, tau_med, color="#b15928", linewidth=1.35, label="Implied Upper-Tail Dependence $\\tau_t^U$")
ax2.fill_between(dates, tau_lo, tau_hi, color="#b15928", alpha=0.20, label="90% Credible Band")
ax2.axhline(float(np.mean(tau_med)), color="black", linestyle="--", linewidth=0.9, label=f"Sample Mean ($\\bar{{\\tau}}^U = {np.mean(tau_med):.4f}$)")
ax2.grid(axis="y", linestyle=":", alpha=0.5)
ax2.set_ylabel("Upper-Tail Dependence ($\\tau_t^U$)")
ax2.set_title(f"Panel B: Implied Cross-Regional Upper-Tail Stress Dependence ($\\hat{{\\nu}} = {nu_hat:.2f}$)", fontweight="bold")
ax2.legend(loc="upper left", fontsize=8, framealpha=0.92)

fig.suptitle("Dynamic Cross-Regional Tail Dependence Across the Global Financial Cycle (2015–2026)", fontsize=11, fontweight="bold", y=0.98)
fig.savefig("fig5_dynamic_copula_tail.pdf", bbox_inches="tight")
fig.savefig("fig5_dynamic_copula_tail.png", bbox_inches="tight")
plt.close(fig)
print("Saved enhanced fig5_dynamic_copula_tail.pdf!")
