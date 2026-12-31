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

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
dates = std_df.index

post = np.load("full_joint_rbpgas_posterior.npz")
draws_nu = post["draws_nu"]
draws_rt = post["draws_rt"]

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
print("Restored original fig5_dynamic_copula_tail.pdf!")
