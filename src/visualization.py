import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec

SIGNAL_COLORS = {
    "Momentum 12-1":     "#1565C0",
    "Reversal 1m":       "#E65100",
    "Low Volatility":    "#2E7D32",
    "Vol-Adj Momentum":  "#AD1457",
    "Residual Momentum": "#6A1B9A",
}
PORT_COLORS = {
    "Equal-Weight Alpha": "#78909C",
    "IC-Weighted Alpha":  "#1565C0",
    "Ledoit-Wolf":        "#E65100",
}

_STYLE = {
    "axes.facecolor":    "#F8F9FA",
    "figure.facecolor":  "white",
    "axes.grid":         True,
    "grid.color":        "#DEE2E6",
    "grid.linewidth":    0.6,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.family":       "sans-serif",
}


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_signal_analysis(ic_dict, save_dir="charts"):
    with plt.rc_context(_STYLE):
        signals  = list(ic_dict.keys())
        mean_ics = [ic_dict[k].mean() for k in signals]
        icirs    = [ic_dict[k].mean() / ic_dict[k].std()
                    if ic_dict[k].std() > 0 else 0.0 for k in signals]
        tstats   = [icir * np.sqrt(len(ic_dict[k]))
                    for icir, k in zip(icirs, signals)]
        ic_pos   = [(ic_dict[k] > 0).mean() * 100 for k in signals]

        fig = plt.figure(figsize=(16, 10))
        gs  = GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.35,
                       height_ratios=[1.6, 1])

        # ── Row 0: Rolling IC time series (spans 3 cols) ─────────────────────
        ax_r = fig.add_subplot(gs[0, :])
        for name, ic in ic_dict.items():
            color   = SIGNAL_COLORS.get(name, "gray")
            rolling = ic.rolling(63, min_periods=20).mean()
            ax_r.plot(rolling.index, rolling.values, label=name,
                      color=color, linewidth=1.8, alpha=0.9)
        ax_r.axhline(0,    color="#212121", linewidth=0.8, linestyle="--", alpha=0.6)
        ax_r.axhline(0.02, color="#43A047", linewidth=1.0, linestyle=":",  alpha=0.8,
                     label="Target IC=0.02")
        ax_r.set_title("Rolling 63-day Information Coefficient by Signal",
                       fontsize=13, fontweight="bold", pad=10)
        ax_r.set_ylabel("IC (Spearman rank correlation)")
        ax_r.legend(loc="upper left", fontsize=9, ncol=3,
                    framealpha=0.9, edgecolor="#DEE2E6")
        ax_r.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax_r.xaxis.set_major_locator(mdates.YearLocator())

        # ── Row 1, col 0: Mean IC ─────────────────────────────────────────────
        ax_ic = fig.add_subplot(gs[1, 0])
        bar_colors = ["#43A047" if v >= 0 else "#E53935" for v in mean_ics]
        ax_ic.bar(range(len(signals)), mean_ics, color=bar_colors, alpha=0.85,
                  edgecolor="white", linewidth=0.5)
        ax_ic.axhline(0.02, color="#1565C0", linewidth=1.2, linestyle="--",
                      label="Target 0.02")
        ax_ic.axhline(0, color="#212121", linewidth=0.8)
        _set_bar_xticks(ax_ic, signals)
        ax_ic.set_title("Mean IC", fontsize=11, fontweight="bold")
        ax_ic.legend(fontsize=8)

        # ── Row 1, col 1: IC t-stat ───────────────────────────────────────────
        # Green = significantly positive IC (good signal)
        # Red   = significantly negative IC (detrimental signal)
        # Grey  = not significant (|t| < 2)
        ax_ts = fig.add_subplot(gs[1, 1])
        bar_colors = ["#43A047" if v >= 2.0 else "#E53935" if v <= -2.0 else "#78909C"
                      for v in tstats]
        ax_ts.bar(range(len(signals)), tstats, color=bar_colors, alpha=0.85,
                  edgecolor="white", linewidth=0.5)
        ax_ts.axhline( 2.0, color="#1565C0", linewidth=1.2, linestyle="--",
                       label="|t| = 2.0")
        ax_ts.axhline(-2.0, color="#1565C0", linewidth=1.2, linestyle="--")
        ax_ts.axhline(0, color="#212121", linewidth=0.8)
        _set_bar_xticks(ax_ts, signals)
        ax_ts.set_title("IC t-stat  (green=sig+, red=sig-, grey=n.s.)",
                        fontsize=11, fontweight="bold")
        ax_ts.legend(fontsize=8)

        # ── Row 1, col 2: IC > 0 % ───────────────────────────────────────────
        ax_pct = fig.add_subplot(gs[1, 2])
        bar_colors = ["#43A047" if v >= 55 else "#E53935" for v in ic_pos]
        ax_pct.bar(range(len(signals)), ic_pos, color=bar_colors, alpha=0.85,
                   edgecolor="white", linewidth=0.5)
        ax_pct.axhline(55, color="#1565C0", linewidth=1.2, linestyle="--",
                       label="Target 55%")
        ax_pct.axhline(50, color="#9E9E9E", linewidth=0.8, linestyle=":")
        _set_bar_xticks(ax_pct, signals)
        ax_pct.set_title("IC > 0 (%)", fontsize=11, fontweight="bold")
        ax_pct.legend(fontsize=8)

        fig.suptitle("Alpha Signal Evaluation Dashboard",
                     fontsize=15, fontweight="bold", y=1.01)
        _save(fig, os.path.join(save_dir, "signal_analysis.png"))


def plot_portfolio_performance(port_dict, save_dir="charts", rf_annual=0.05,
                               spy_returns=None):
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(
            3, 1, figsize=(14, 12), sharex=True,
            gridspec_kw={"height_ratios": [4, 2, 2]},
        )
        fig.subplots_adjust(hspace=0.06)

        # Optional SPY benchmark (buy-and-hold, long-only)
        if spy_returns is not None:
            spy_r   = spy_returns.dropna()
            spy_cum = (1 + spy_r).cumprod()
            axes[0].plot(spy_cum.index, spy_cum.values, label="SPY (buy & hold)",
                         color="#9E9E9E", linewidth=1.2, linestyle="--", alpha=0.7)
            spy_dd = (spy_cum / spy_cum.cummax() - 1) * 100
            axes[1].plot(spy_dd.index, spy_dd.values,
                         color="#9E9E9E", linewidth=1.0, linestyle="--", alpha=0.7)
            spy_roll_ret = spy_r.rolling(252).mean() * 252
            spy_roll_vol = spy_r.rolling(252).std() * np.sqrt(252)
            spy_roll_sh  = (spy_roll_ret - rf_annual) / spy_roll_vol.replace(0, np.nan)
            axes[2].plot(spy_roll_sh.index, spy_roll_sh.values, label="SPY",
                         color="#9E9E9E", linewidth=1.0, linestyle="--", alpha=0.7)

        for name, ret in port_dict.items():
            r     = ret.dropna()
            color = PORT_COLORS.get(name, "#607D8B")
            lw    = 2.0 if "IC-Weighted" in name else 1.4

            cum = (1 + r).cumprod()
            axes[0].plot(cum.index, cum.values, label=name, color=color,
                         linewidth=lw, alpha=0.9)

            dd = (cum / cum.cummax() - 1) * 100
            axes[1].fill_between(dd.index, dd.values, 0,
                                 color=color, alpha=0.18)
            axes[1].plot(dd.index, dd.values, color=color, linewidth=1.0)

            roll_ret = r.rolling(252).mean() * 252
            roll_vol = r.rolling(252).std() * np.sqrt(252)
            roll_sh  = (roll_ret - rf_annual) / roll_vol.replace(0, np.nan)
            axes[2].plot(roll_sh.index, roll_sh.values, label=name,
                         color=color, linewidth=lw, alpha=0.85)

        axes[0].axhline(1.0, color="#9E9E9E", linewidth=0.8,
                        linestyle="--", alpha=0.6)
        axes[0].set_title("Cumulative NAV (log scale)  —  SPY shown for regime context (L/S is market-neutral)",
                          fontsize=12, fontweight="bold", pad=6)
        axes[0].set_ylabel("NAV  (start = 1)")
        axes[0].set_yscale("log")
        axes[0].legend(fontsize=9, framealpha=0.9, edgecolor="#DEE2E6")

        axes[1].axhline(0, color="#212121", linewidth=0.8)
        axes[1].set_title("Drawdown", fontsize=12, fontweight="bold", pad=6)
        axes[1].set_ylabel("Drawdown (%)")

        axes[2].axhline(0, color="#212121", linewidth=0.8, linestyle="--")
        axes[2].set_title("Rolling 252-day Sharpe Ratio  (clipped at ±5 for readability)",
                          fontsize=12, fontweight="bold", pad=6)
        axes[2].set_ylabel("Sharpe")
        axes[2].set_ylim(-5, 5)   # clip extreme warmup-period artifacts
        axes[2].legend(fontsize=9, framealpha=0.9, edgecolor="#DEE2E6")
        axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axes[2].xaxis.set_major_locator(mdates.YearLocator())

        fig.suptitle("Portfolio Performance  2015–2024  |  Sector-Neutral Long/Short",
                     fontsize=14, fontweight="bold")
        _save(fig, os.path.join(save_dir, "portfolio_performance.png"))


def plot_ic_heatmap(ic_dict, save_dir="charts"):
    import seaborn as sns

    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(
            len(ic_dict), 1,
            figsize=(16, 2.2 * len(ic_dict)),
            sharex=True,
        )
        if len(ic_dict) == 1:
            axes = [axes]
        fig.subplots_adjust(hspace=0.25)

        for ax, (name, ic) in zip(axes, ic_dict.items()):
            monthly = ic.resample("ME").mean().to_frame(name="IC")
            monthly["Year"]  = monthly.index.year
            monthly["Month"] = monthly.index.month
            pivot = monthly.pivot(index="Year", columns="Month", values="IC")
            pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                             "Jul","Aug","Sep","Oct","Nov","Dec"]

            vmax = max(abs(pivot.values[~np.isnan(pivot.values)]).max(), 0.05)
            sns.heatmap(
                pivot, ax=ax, cmap="RdYlGn", center=0,
                vmin=-vmax, vmax=vmax,
                linewidths=0.4, linecolor="#E0E0E0",
                annot=True, fmt=".2f", annot_kws={"size": 7},
                cbar_kws={"shrink": 0.6},
            )
            ax.set_title(name, fontsize=10, fontweight="bold")
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.tick_params(axis="x", rotation=0, labelsize=8)
            ax.tick_params(axis="y", rotation=0, labelsize=8)

        fig.suptitle("Monthly Mean IC by Signal  (green = positive predictive power)",
                     fontsize=13, fontweight="bold", y=1.01)
        _save(fig, os.path.join(save_dir, "ic_heatmap.png"))


def plot_regime_analysis(ic_dict, market_returns, save_dir="charts"):
    roll_mkt  = market_returns.rolling(63).sum()
    bull_mask = roll_mkt > 0
    bear_mask = roll_mkt <= 0

    signals   = list(ic_dict.keys())
    bull_ics, bear_ics = [], []
    for k in signals:
        ic = ic_dict[k]
        b_idx  = bull_mask.reindex(ic.index).fillna(False)
        br_idx = bear_mask.reindex(ic.index).fillna(False)
        bull_ics.append(ic[b_idx].mean())
        bear_ics.append(ic[br_idx].mean())

    x     = np.arange(len(signals))
    width = 0.35
    bull_pct = bull_mask.mean() * 100
    bear_pct = 100 - bull_pct

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(12, 6))

        bars_bull = ax.bar(x - width / 2, bull_ics, width, label=f"Bull ({bull_pct:.0f}% of days)",
                           color="#1565C0", alpha=0.80, edgecolor="white")
        bars_bear = ax.bar(x + width / 2, bear_ics, width, label=f"Bear ({bear_pct:.0f}% of days)",
                           color="#E53935", alpha=0.80, edgecolor="white")

        ax.axhline(0,    color="#212121", linewidth=0.8)
        ax.axhline(0.02, color="#43A047", linewidth=1.0, linestyle="--", alpha=0.8,
                   label="Target IC=0.02")
        ax.axhline(-0.02, color="#43A047", linewidth=1.0, linestyle="--", alpha=0.8)

        ax.set_xticks(x)
        ax.set_xticklabels([s.replace(" ", "\n") for s in signals], fontsize=9)
        ax.set_ylabel("Mean IC (Spearman rank correlation)")
        ax.set_title(
            "Signal IC by Market Regime  (rolling 63-day market return)\n"
            "Reversal peaks in bear | Momentum fails in bear | Low-vol broken across all regimes",
            fontsize=12, fontweight="bold", pad=10,
        )
        ax.legend(fontsize=9, framealpha=0.9, edgecolor="#DEE2E6")

        # Value labels on bars
        for bar in (*bars_bull, *bars_bear):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + (0.001 if h >= 0 else -0.003),
                    f"{h:.3f}", ha="center", va="bottom" if h >= 0 else "top",
                    fontsize=7.5, color="#212121")

        fig.suptitle("Factor Regime Analysis  |  S&P 500 2015–2024",
                     fontsize=13, fontweight="bold")
        _save(fig, os.path.join(save_dir, "regime_analysis.png"))


# ── helpers ───────────────────────────────────────────────────────────────────

def _set_bar_xticks(ax, signals):
    ax.set_xticks(range(len(signals)))
    ax.set_xticklabels(
        [s.replace(" ", "\n") for s in signals],
        fontsize=8,
    )
