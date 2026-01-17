import matplotlib.pyplot as plt


def plot_time_series(series, title="Time Series"):
    plt.figure(figsize=(12, 6))
    plt.plot(series)
    plt.title(title)
    plt.grid(True)
    plt.show()


def plot_decomposition(decomp):
    fig, axes = plt.subplots(3, 1, figsize=(12, 6))
    decomp["trend"].plot(ax=axes[0], title="Trend")
    decomp["seasonal"].plot(ax=axes[1], title="Seasonality")
    decomp["resid"].plot(ax=axes[2], title="Residuals")
    plt.tight_layout()
    plt.show()
