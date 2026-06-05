import numpy as np
import pandas as pd

IC_WINDOW = 63  # trailing days for rolling IC weights (see portfolio.py)


def information_coefficient(signal, fwd_returns):
    stacked = signal.stack().rename("sig").to_frame()
    stacked["fwd"] = fwd_returns.stack()
    stacked = stacked.dropna()

    def _spearman(g):
        return g["sig"].corr(g["fwd"], method="spearman") if len(g) >= 5 else float("nan")

    return stacked.groupby(level=0).apply(_spearman).dropna()


def evaluate_signal(signal, fwd_returns, name="Signal"):
    ic     = information_coefficient(signal, fwd_returns)
    icir   = ic.mean() / ic.std() if ic.std() > 0 else 0.0
    tstat  = icir * np.sqrt(len(ic))   # IC t-stat = ICIR × √N

    print(f"\n--- {name} ---")
    print(f"  Mean IC:    {ic.mean():.4f}  (target: > 0.02)")
    print(f"  IC Std:     {ic.std():.4f}")
    print(f"  IR (ICIR):  {icir:.3f}  (target: > 0.3)")
    print(f"  IC t-stat:  {tstat:.2f}  (|t| > 2.0 = statistically significant)")
    print(f"  IC > 0:     {(ic > 0).mean()*100:.1f}%  (target: > 55%)")
    return ic
