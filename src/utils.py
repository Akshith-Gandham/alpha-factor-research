import pandas as pd


def cross_section_rank(df):
    return df.rank(axis=1, pct=True)


def winsorize(df, pct=0.05):
    lo = df.quantile(pct, axis=1)
    hi = df.quantile(1 - pct, axis=1)
    return df.clip(lower=lo, upper=hi, axis=0)
