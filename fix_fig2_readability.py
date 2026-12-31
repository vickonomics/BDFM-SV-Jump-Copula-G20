import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.dpi": 300,
})

std_df = pd.read_csv("g20_68_weekly_stress.csv", index_col="Date", parse_dates=True)
series_labels = std_df.columns.tolist()
M = len(series_labels)
N_AE = 36

post = np.load("full_joint_rbpgas_posterior.npz")
draws_Lambda = post["draws_Lambda"]

def hpdi_90(x):
    s = np.sort(x)
    k = int(np.floor(0.90 * len(s)))
    idx = np.argmin(s[k:] - s[: len(s) - k])
    return float(s[idx]), float(s[idx + k])

lam_G_med = np.median(draws_Lambda[:, :, 0], axis=0)
lam_G_lo = np.array([hpdi_90(draws_Lambda[:, m, 0])[0] for m in range(M)])
lam_G_hi = np.array([hpdi_90(draws_Lambda[:, m, 0])[1] for m in range(M)])

lam_R_med = np.zeros(M)
lam_R_lo = np.zeros(M)
lam_R_hi = np.zeros(M)
for m in range(M):
    col = 1 if m < N_AE else 2
    lam_R_med[m] = np.median(draws_Lambda[:, m, col])
    lam_R_lo[m], lam_R_hi[m] = hpdi_90(draws_Lambda[:, m, col])

def plot_two_panel_loadings(med, lo, hi, xlabel_str, title_str, out_prefix):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 9.2), sharex=True)

    # Left Panel: Advanced Economies (36 series)
    y_ae = np.arange(N_AE)
    ax1.barh(y_ae, med[:N_AE], color="#1f77b4", alpha=0.85, height=0.72)
    ax1.errorbar(
        med[:N_AE], y_ae,
        xerr=[med[:N_AE] - lo[:N_AE], hi[:N_AE] - med[:N_AE]],
        fmt="none", ecolor="black", elinewidth=0.9, capsize=2.0
    )
    ax1.axvline(0, color="black", linewidth=0.9)
    ax1.set_yticks(y_ae)
    ax1.set_yticklabels(series_labels[:N_AE], fontsize=9.5, fontweight="medium")
    ax1.invert_yaxis()
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.set_title("Panel A: Advanced Economies ($N_{AE} = 9, M_{AE} = 36$)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel(xlabel_str, fontsize=10)

    # Right Panel: Emerging Markets (32 series)
    y_em = np.arange(M - N_AE)
    ax2.barh(y_em, med[N_AE:], color="#d62728", alpha=0.85, height=0.72)
    ax2.errorbar(
        med[N_AE:], y_em,
        xerr=[med[N_AE:] - lo[N_AE:], hi[N_AE:] - med[N_AE:]],
        fmt="none", ecolor="black", elinewidth=0.9, capsize=2.0
    )
    ax2.axvline(0, color="black", linewidth=0.9)
    ax2.set_yticks(y_em)
    ax2.set_yticklabels(series_labels[N_AE:], fontsize=9.5, fontweight="medium")
    ax2.invert_yaxis()
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.set_title("Panel B: Emerging Markets ($N_{EM} = 8, M_{EM} = 32$)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel(xlabel_str, fontsize=10)

    fig.suptitle(title_str, fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(f"{out_prefix}.pdf")
    fig.savefig(f"{out_prefix}.png")
    plt.close(fig)

plot_two_panel_loadings(
    lam_G_med, lam_G_lo, lam_G_hi,
    "Posterior Median Global Loading ($\\lambda_m^G$) & 90% HPDI",
    "Global Financial Cycle Factor Loadings Across All 68 G20 Indicators",
    "fig2a_global_loadings"
)

plot_two_panel_loadings(
    lam_R_med, lam_R_lo, lam_R_hi,
    "Posterior Median Regional Loading ($\\lambda_m^{AE} / \\lambda_m^{EM}$) & 90% HPDI",
    "Regional Block Factor Loadings Across All 68 G20 Indicators",
    "fig2b_regional_loadings"
)

print("Regenerated fig2a_global_loadings and fig2b_regional_loadings with large 9.5pt two-panel labels!")
