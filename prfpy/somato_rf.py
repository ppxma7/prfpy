import numpy as np
import scipy.stats as stats

def gauss1D(x, mu, sigma, normalize_RFs=False):
    """Simple 1D Gaussian."""
    rf = np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))
    if normalize_RFs:
        rf /= np.sum(rf)
    return rf