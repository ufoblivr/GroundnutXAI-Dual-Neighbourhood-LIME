"""Dual-neighbourhood LIME v1. Use fit() for the primary model or request L4 explicitly."""
from .common import PRIMARY, EXTENSION, SEEDS
from .fit import train, importance, probability

def fit(key, seed, labels, zs, ps, zw, pw, *, method=PRIMARY):
    """Return ((near, broad), diagnostics). Each surface is (coefficients, interactions, centers)."""
    if method not in (PRIMARY, EXTENSION):
        raise ValueError("Expected L0 or L4")
    models, diagnostics = train(key, seed, labels, zs, ps, zw, pw)
    return models[method], diagnostics[method]
