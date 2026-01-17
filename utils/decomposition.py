from statsmodels.tsa.seasonal import seasonal_decompose


def decompose_series(series, model="additive", period=12):
    result = seasonal_decompose(series, model=model, period=period)
    return {
        "trend": result.trend,
        "seasonal": result.seasonal,
        "resid": result.resid
    }
