"""
Black-Scholes-Merton pricer for European calls: price, the five Greeks, and implied vol.

Conventions
    S  spot, K strike, r continuously compounded risk-free rate,
    T  time to expiry in years, z  volatility (sigma), annualized
    vega and rho are per 1 percentage point (divided by 100)
    theta is per year
"""

import math

from scipy.stats import norm
from scipy.optimize import brentq


def price(S, K, r, T, z):
    if T <= 0 or z <= 0:
        raise ValueError("T and z must be greater than 0")
    d1 = float((math.log(S/K) + ((r + ((z ** 2)/2)) * T)) / (z * math.sqrt(T)))
    d2 = float(d1 - (z * math.sqrt(T)))
    return (S * norm.cdf(d1)) - ((K * (math.e ** (-r*T))) * norm.cdf(d2))


def delta(S, K, r, T, z):
    if T <= 0 or z <= 0:
        raise ValueError("T and z must be greater than 0")
    d1 = float((math.log(S/K) + ((r + ((z ** 2)/2)) * T)) / (z * math.sqrt(T)))
    return norm.cdf(d1)


def gamma(S, K, r, T, z):
    if T <= 0 or z <= 0 or S <= 0:
        raise ValueError("T, z, and S must be greater than 0")
    d1 = float((math.log(S/K) + ((r + ((z ** 2)/2)) * T)) / (z * math.sqrt(T)))
    return norm.pdf(d1)/(S * z * math.sqrt(T))


def vega(S, K, r, T, z):
    if T <= 0 or z <= 0:
        raise ValueError("T and z must be greater than 0")
    d1 = float((math.log(S/K) + ((r + ((z ** 2)/2)) * T)) / (z * math.sqrt(T)))
    return (S * norm.pdf(d1) * (T**.5))/100


def theta(S, K, r, T, z):
    if T <= 0 or z <= 0:
        raise ValueError("T and z must be greater than 0")
    d1 = float((math.log(S/K) + ((r + ((z ** 2)/2)) * T)) / (z * math.sqrt(T)))
    d2 = float(d1 - (z * math.sqrt(T)))
    return -((S * norm.pdf(d1) * z) / (2 * math.sqrt(T))) - (r * K * (math.e ** (-r * T)) * norm.cdf(d2))


def rho(S, K, r, T, z):
    if T <= 0 or z <= 0:
        raise ValueError("T and z must be greater than 0")
    d1 = float((math.log(S/K) + ((r + ((z ** 2)/2)) * T)) / (z * math.sqrt(T)))
    d2 = float(d1 - (z * math.sqrt(T)))
    return (K * T * (math.e ** (-r * T)) * norm.cdf(d2)) / 100


def IV(S, K, r, T, mp, z=1):
    """Implied vol from market price mp: Newton-Raphson, falling back to Brent's method."""
    y = lambda z : price(S, K, r, T, z) - mp
    intrinsic = max(S -  K * (math.e **(-r * T)), 0)
    if mp <= intrinsic or mp >= S:
        return None
    for _ in range(200):
        fz = y(z)
        v = vega(S, K, r, T, z)
        if abs(v) < 1e-8:
            break
        z_next = z - (fz/(v * 100))
        if z_next <= 0:
            break
        if abs(z_next - z) < 1e-9:
            return z_next
        z = z_next
    try:
        return brentq(y, 1e-6, 5.0)
    except ValueError:
        return None
