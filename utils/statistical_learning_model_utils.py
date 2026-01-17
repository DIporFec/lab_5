import numpy as np
from sklearn.metrics import mean_squared_error


def train_polynomial_models(t: list, y: list, degrees: list):
    models = {}
    mse_scores = {}
    for d in degrees:
        coeffs = np.polyfit(t, y, deg=d)
        y_pred = np.polyval(coeffs, t)
        mse = mean_squared_error(y, y_pred)
        models[d] = coeffs
        mse_scores[d] = mse
    return models, mse_scores


def select_best_model(models, mse_scores):
    best_degree = min(mse_scores, key=mse_scores.get)
    return best_degree, models[best_degree], mse_scores[best_degree]


def forecast_polynomial(coeffs, t, forecast_ratio=0.5):
    horizon = int(len(t) * forecast_ratio)
    t_forecast = np.arange(len(t) + horizon)
    y_forecast = np.polyval(coeffs, t_forecast)
    return t_forecast, y_forecast
