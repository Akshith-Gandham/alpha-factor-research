import numpy as np

TRADING_DAYS   = 252
RISK_FREE_RATE = 0.05  # annualized risk-free rate (5% during 2015-2024)


def turnover_stats(weights_df, transaction_cost=0.001, name="Portfolio"):
    daily_to      = (weights_df - weights_df.shift(1)).abs().sum(axis=1).dropna()
    annual_one_way = daily_to.mean() * TRADING_DAYS / 2   # one-way (not round-trip)
    implied_drag   = daily_to.mean() * transaction_cost * TRADING_DAYS
    print(f"  [{name}] Ann. One-Way Turnover: {annual_one_way*100:.1f}%  |  "
          f"Implied Annual Cost: {implied_drag*100:.2f}%")
    return {"annual_one_way_turnover": annual_one_way, "implied_annual_cost": implied_drag}


def backtest_stats(returns_series, rf_annual=RISK_FREE_RATE, name="Portfolio"):
    r       = returns_series.dropna()
    ann_ret = r.mean() * TRADING_DAYS
    ann_vol = r.std() * np.sqrt(TRADING_DAYS)
    sharpe  = (ann_ret - rf_annual) / ann_vol if ann_vol > 0 else 0.0

    cum      = (1 + r).cumprod()
    drawdown = (cum / cum.cummax() - 1).min()
    calmar   = ann_ret / abs(drawdown) if drawdown != 0 else 0.0

    # Semi-deviation: RMS of negative returns over the full period (Sortino standard)
    semi_dev = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(TRADING_DAYS)
    sortino  = (ann_ret - rf_annual) / semi_dev if semi_dev > 0 else 0.0

    print(f"\n=== {name} ===")
    print(f"  Ann. Return:  {ann_ret*100:+.2f}%")
    print(f"  Ann. Vol:     {ann_vol*100:.2f}%")
    print(f"  Sharpe:       {sharpe:.3f}")
    print(f"  Sortino:      {sortino:.3f}")
    print(f"  Max Drawdown: {drawdown*100:.2f}%")
    print(f"  Calmar:       {calmar:.3f}")

    return {
        "ann_ret": ann_ret, "ann_vol": ann_vol,
        "sharpe":  sharpe,  "sortino": sortino,
        "max_dd":  drawdown, "calmar": calmar,
    }
