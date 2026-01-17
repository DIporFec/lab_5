import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.tsa.seasonal import seasonal_decompose


def time_series_properties(series, seasonal_period=None):
    series = pd.Series(series).dropna()

    mean = series.mean()
    variance = series.var()
    std = series.std()
    min_val = series.min()
    max_val = series.max()

    skewness = skew(series)
    kurt = kurtosis(series)

    adf_stat, p_value, _, _, _, _ = adfuller(series)
    stationary = p_value < 0.05

    acf_vals = acf(series, nlags=10, fft=True)
    acf_lag1 = acf_vals[1]
    acf_lag7 = acf_vals[7] if len(acf_vals) > 7 else np.nan

    trend_strength = np.nan
    seasonality_strength = np.nan

    if seasonal_period is not None and len(series) > seasonal_period * 2:
        decomposition = seasonal_decompose(
            series,
            model="additive",
            period=seasonal_period,
            extrapolate_trend="freq"
        )

        resid_var = np.var(decomposition.resid.dropna())
        trend_var = np.var(decomposition.trend.dropna())
        seasonal_var = np.var(decomposition.seasonal.dropna())

        trend_strength = 1 - resid_var / (trend_var + resid_var)
        seasonality_strength = 1 - resid_var / (seasonal_var + resid_var)

    return {
        "mean": mean,
        "variance": variance,
        "std": std,
        "min": min_val,
        "max": max_val,
        "skewness": skewness,
        "kurtosis": kurt,
        "adf_statistic": adf_stat,
        "adf_p_value": p_value,
        "stationary": stationary,
        "acf_lag1": acf_lag1,
        "acf_lag7": acf_lag7,
        "trend_strength": trend_strength,
        "seasonality_strength": seasonality_strength
    }
