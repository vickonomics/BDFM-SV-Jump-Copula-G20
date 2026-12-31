import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "figure.dpi": 300,
})

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
dates = std_df.index
Y = std_df.values
T, M = Y.shape

fomc_df = pd.read_csv("unified_fomc_surprises_2015_2026.csv")
S_fed_abs = fomc_df["S_Fed_Std"].values

post = np.load("full_joint_rbpgas_posterior.npz")
fG_med = np.median(post["draws_f"][:, :, 0], axis=0)
hG_med = np.median(post["draws_hG"], axis=0)
J_prob = np.mean(post["draws_J"], axis=0)

# 1. Cycle Characteristics (Duration, Amplitude, Volatility Asymmetry)
high_vol = hG_med > np.median(hG_med)
runs_stress = [len(list(g)) for k, g in itertools.groupby(high_vol) if k]
runs_calm = [len(list(g)) for k, g in itertools.groupby(~high_vol) if k]
skew_hG = float(pd.Series(hG_med).skew())
skew_J = float(pd.Series(J_prob).skew())

print("=== GFC CYCLE CHARACTERISTICS (2015-2026) ===")
print(f"GFC Amplitude (Peak-Trough)  : {np.max(fG_med) - np.min(fG_med):.3f} SD")
print(f"Volatility Skewness (h_t^G)  : {skew_hG:+.3f} | Jump Prob Skewness: {skew_J:+.3f}")
print(f"High-Vol Regime Spell Mean   : {np.mean(runs_stress):.1f} weeks | Calm Regime Spell Mean: {np.mean(runs_calm):.1f} weeks")

# 2. Triggering Forces Attribution for Elevated Jump Episodes (P(J_t=1) > 0.08, >3.4x baseline 2.33%)
jump_weeks = J_prob > 0.08
fomc_trig = jump_weeks & (S_fed_abs > 0.5)
vol_trig = jump_weeks & (hG_med > -0.5) & (~fomc_trig)
other_trig = jump_weeks & (~fomc_trig) & (~vol_trig)
n_jw = int(np.sum(jump_weeks))

print("\n=== TRIGGERING FORCES OF ELEVATED GFC JUMP EPISODES (P(J_t=1) > 0.08) ===")
print(f"Total Elevated Jump Weeks    : {n_jw}")
print(f"  - FOMC Monetary Surprises  : {np.sum(fomc_trig)} ({100*np.sum(fomc_trig)/max(n_jw,1):.1f}%)")
print(f"  - Endogenous Vol Feedback  : {np.sum(vol_trig)} ({100*np.sum(vol_trig)/max(n_jw,1):.1f}%)")
print(f"  - Exogenous Macro Shocks   : {np.sum(other_trig)} ({100*np.sum(other_trig)/max(n_jw,1):.1f}%)")

# 3. Hamilton (2018) Regression Filter (h=26w, p=4) on Cumulative GFC Level & G20 Equity/Credit Activity Index
eq_cds_cols = [c for c in std_df.columns if c.endswith("_EQ") or c.endswith("_CDS")]
g20_act_level = np.cumsum(std_df[eq_cds_cols].mean(axis=1).values)
gfc_level = np.cumsum(fG_med)

def hamilton_filter(series, h=26, p=4):
    Y_h = series[h + p - 1 :]
    X_h = np.column_stack([np.ones(len(Y_h))] + [series[p - 1 - j : len(series) - h - j] for j in range(p)])
    b = np.linalg.lstsq(X_h, Y_h, rcond=None)[0]
    res = Y_h - X_h @ b
    return (res - np.mean(res)) / np.std(res)

gfc_ham = hamilton_filter(gfc_level, h=26, p=4)
gbc_ham = hamilton_filter(g20_act_level, h=26, p=4)
dates_aligned = dates[26 + 4 - 1 :]

lags = np.arange(-12, 13)  # l < 0 means GFC leads Global Activity Cycle by |l| weeks
corrs = []
for l in lags:
    if l < 0:
        c = np.corrcoef(gfc_ham[:l], gbc_ham[-l:])[0, 1]
    elif l > 0:
        c = np.corrcoef(gfc_ham[l:], gbc_ham[:-l])[0, 1]
    else:
        c = np.corrcoef(gfc_ham, gbc_ham)[0, 1]
    corrs.append(c)

best_idx = int(np.argmax(corrs))
best_lag = int(lags[best_idx])
print(f"\n=== HAMILTON (2018) CYCLE LEAD-LAG NEXUS ===")
print(f"Contemporaneous Corr (l=0)   : {corrs[12]:+.3f}")
print(f"Peak Cross-Correlation       : {corrs[best_idx]:+.3f} at lag l = {best_lag} weeks")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 5.4), gridspec_kw={"hspace": 0.36})

ax1.plot(dates_aligned, gfc_ham, color="#1f77b4", linewidth=1.35, label="Hamilton-Filtered Global Financial Cycle ($f_t^G$)")
ax1.plot(dates_aligned, gbc_ham, color="#d62728", linestyle="--", linewidth=1.35, label="Hamilton-Filtered G20 Macro-Financial Activity Cycle")
ax1.axhline(0, color="gray", linestyle=":", linewidth=0.8)
ax1.set_ylabel("Cyclical Component (SD)")
ax1.set_title("Panel A: Global Financial Cycle vs. Hamilton (2018) G20 Macro-Financial Cycle", fontweight="bold")
ax1.legend(loc="upper left", framealpha=0.92)
ax1.grid(axis="y", linestyle=":", alpha=0.45)

ax2.bar(lags, corrs, color=["#d62728" if l < 0 else "#4c72b0" for l in lags], alpha=0.85, width=0.7)
ax2.axvline(0, color="black", linewidth=0.9)
ax2.set_xlabel("Lead/Lag Horizon $\\ell$ in Weeks ($\\ell < 0$: GFC Leads Macro-Financial Activity)")
ax2.set_ylabel("Cross-Correlation")
ax2.set_title("Panel B: Dynamic Lead–Lag Cross-Correlation Across $\\ell \\in [-12, +12]$ Weeks", fontweight="bold")
ax2.grid(axis="y", linestyle=":", alpha=0.45)

fig.savefig("fig_gfc_business_cycle.pdf", bbox_inches="tight")
fig.savefig("fig_gfc_business_cycle.png", bbox_inches="tight")
plt.close(fig)
print("Saved clean fig_gfc_business_cycle.pdf!")
