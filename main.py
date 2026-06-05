import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd

from src.data_ingestion import get_sp500_universe, load_price_data
from src.signals import (
    momentum_12_1, reversal_1m, low_volatility,
    volume_weighted_momentum, residual_momentum,
)
from src.evaluation import evaluate_signal
from src.portfolio import combine_signals, build_portfolio
from src.backtest import backtest_stats, turnover_stats, TRADING_DAYS
from src.risk import sector_neutralize, ledoit_wolf_portfolio
from src.visualization import (
    plot_signal_analysis,
    plot_portfolio_performance,
    plot_ic_heatmap,
    plot_regime_analysis,
)

OOS_START = "2020-01-01"  # out-of-sample period begins here


def _fetch_spy_returns(start="2015-01-01", end="2024-12-31"):
    try:
        spy = yf.download("SPY", start=start, end=end,
                          auto_adjust=True, progress=False)
        return spy["Close"].pct_change().squeeze()
    except Exception:
        return None


def main():
    print("=" * 60)
    print("Alpha Factor Research Pipeline  |  S&P 500 Universe")
    print("=" * 60)

    # ── 1. Universe & data ───────────────────────────────────────
    tickers, sector_map = get_sp500_universe()
    close, volume, returns = load_price_data(tickers, cache_prefix="sp500")
    sector_map = {t: s for t, s in sector_map.items() if t in close.columns}
    print(f"Universe: {len(close.columns)} stocks, "
          f"{len(set(sector_map.values()))} sectors, "
          f"{len(close)} trading days")

    market_returns = returns.mean(axis=1)
    fwd_5d         = returns.shift(-5).rolling(5).sum()

    # ── 2. Alpha signals ─────────────────────────────────────────
    print("\n[1/5] Building alpha signals...")
    raw_signals = {
        "Momentum 12-1":     momentum_12_1(close),
        "Reversal 1m":       reversal_1m(close),
        "Low Volatility":    low_volatility(returns),
        "Vol-Adj Momentum":  volume_weighted_momentum(close, volume),
        "Residual Momentum": residual_momentum(returns, market_returns),
    }

    # ── 3. Barra-style sector neutralization ─────────────────────
    print("[2/5] Applying sector neutralization...")
    signals = {k: sector_neutralize(v, sector_map) for k, v in raw_signals.items()}

    # ── 4. IC / ICIR evaluation ──────────────────────────────────
    print("\n[3/5] Evaluating signals (full period)...")
    ic_dict = {name: evaluate_signal(sig, fwd_5d, name)
               for name, sig in signals.items()}

    # ── 5. Signal combination ────────────────────────────────────
    print("\n[4/5] Combining signals...")
    alpha_ew  = combine_signals(signals, method="equal_weight")
    alpha_icw = combine_signals(signals, ic_dict=ic_dict, method="ic_weighted")

    # ── 6. Portfolio construction & backtest ─────────────────────
    print("\n[5/5] Backtesting portfolios...")
    port_ew  = build_portfolio(alpha_ew,  returns)
    port_icw = build_portfolio(alpha_icw, returns)
    print("  Running Ledoit-Wolf portfolio (monthly covariance refit)...")
    port_lw  = ledoit_wolf_portfolio(alpha_ew, returns)

    port_results = {
        "Equal-Weight Alpha": port_ew,
        "IC-Weighted Alpha":  port_icw,
        "Ledoit-Wolf":        port_lw,
    }

    print("\n--- Full-period results (2015-2024) ---")
    for name, p in port_results.items():
        backtest_stats(p, name=name)

    # ── OOS evaluation (2020–2024) ───────────────────────────────
    print("\n--- Out-of-sample results (2020-2024) ---")
    print("  (IC weights trained on trailing data -- no look-ahead at any date)")
    for name, p in port_results.items():
        oos = p.loc[OOS_START:]
        backtest_stats(oos, name=f"{name} [OOS]")

    # ── Turnover analysis ────────────────────────────────────────
    # Reconstruct weight DataFrames directly from combined alpha signals.
    # High one-way turnover (~9000%+) is expected for daily-rebalanced decile strategies
    # with near-zero IC — ~9 stocks change per decile per day. A real implementation
    # would use signal smoothing or weekly rebalancing to reduce costs.
    print("\n--- Portfolio turnover ---")
    ranked_ew  = alpha_ew.rank(axis=1, pct=True)
    ranked_icw = alpha_icw.rank(axis=1, pct=True)

    def _weights_from_ranked(ranked):
        long_mask  = (ranked > 0.9).astype(float)
        short_mask = (ranked < 0.1).astype(float)
        n_long  = long_mask.sum(axis=1).replace(0, float("nan"))
        n_short = short_mask.sum(axis=1).replace(0, float("nan"))
        return (long_mask.divide(n_long, axis=0).fillna(0)
                - short_mask.divide(n_short, axis=0).fillna(0))

    turnover_stats(_weights_from_ranked(ranked_ew),  name="Equal-Weight Alpha")
    turnover_stats(_weights_from_ranked(ranked_icw), name="IC-Weighted Alpha")

    print("\n" + "=" * 60)
    print("Notes:")
    print(f"  - Sector-neutral L/S (zero market beta by construction).")
    print(f"  - IC-weighted: trailing 63-day rolling IC, 1-day lag (no look-ahead).")
    print(f"  - LW: monthly covariance refit, min-var weights per decile.")
    print(f"  - OOS split: {OOS_START} -- IC weights trained on trailing data only.")
    print("=" * 60)

    # ── 7. Visualizations ────────────────────────────────────────
    print("\nGenerating charts -> charts/")
    spy_ret = _fetch_spy_returns()
    if spy_ret is not None:
        # Align SPY to portfolio dates
        spy_ret = spy_ret.reindex(port_ew.index)
        print("  SPY benchmark loaded for overlay.")

    plot_signal_analysis(ic_dict)
    plot_portfolio_performance(port_results, spy_returns=spy_ret)
    plot_ic_heatmap(ic_dict)
    plot_regime_analysis(ic_dict, market_returns)
    print("Done.")


if __name__ == "__main__":
    main()
