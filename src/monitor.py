import numpy as np
from .features import FEATURES, build_offline

def psi(a, b, bins=10):
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))[1:-1]
    frac = lambda x: np.bincount(np.searchsorted(edges, x, side="right"),
                                 minlength=len(edges) + 1) / len(x) + 1e-4
    p, q = frac(a), frac(b)
    return float(np.sum((q - p) * np.log(q / p)))

def drift(bundle, df_new):
    X, _ = build_offline(df_new)
    X = X[len(X)//5:]                             # skip cold-start rows
    for i, name in enumerate(FEATURES):
        v = psi(bundle["train_X"][:, i], X[:, i])
        print(f"{name:18s} PSI={v:6.3f} {'DRIFT' if v > .2 else ''}")
