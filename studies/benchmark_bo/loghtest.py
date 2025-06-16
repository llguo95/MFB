import numpy as np
from scipy.special import erfc, erfcx
from scipy.stats import norm

import botorch.acquisition.analytic

x = np.linspace(0.5, 1, 100)[:, None]


def logerfcx_1d(x):
    if x < 0:
        y = np.log(erfc(x))
    else:
        y = np.log(erfcx(x))
    return y


def log1mexp_1d(x):
    if x > -np.log(2):
        y = np.log(-np.expm1(x))
    else:
        y = np.log1p(-np.exp(x))
    return y


def logh_1d(z):
    if z > -1:
        y = np.log(norm.pdf(z) + z * norm.cdf(z))
    else:
        y = -z * z / 2 - np.log(2 * np.pi) / 2 + log1mexp_1d(
            logerfcx_1d(-z / np.sqrt(2)) * np.abs(z) + np.log(np.pi / 2) / 2
        )
    return y


def logh(x):
    y = np.apply_along_axis(func1d=logh_1d, axis=1, arr=x)
    return y


print(logh(x))
