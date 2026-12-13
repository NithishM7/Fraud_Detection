from src.features import compute_and_update, new_state, FEATURES
from src.monitor import psi
import numpy as np

def ev(ts, amt=10.0, device="a"):
    return {"ts": ts, "amount": amt, "device": device, "counterparty": "m", "kind": "purchase"}

def test_no_leakage_and_windows():
    s = new_state()
    f = dict(zip(FEATURES, compute_and_update(ev(0), s)))
    assert f["cnt_1h"] == 0                        # current event not counted
    f = dict(zip(FEATURES, compute_and_update(ev(100, 30, "b"), s)))
    assert (f["cnt_1h"], f["new_device"], f["amt_ratio"]) == (1, 1, 3.0)
    f = dict(zip(FEATURES, compute_and_update(ev(90000), s)))
    assert (f["cnt_24h"], f["cnt_7d"]) == (0, 2)

def test_psi():
    a = np.random.default_rng(0).normal(size=5000)
    assert psi(a, a) < .01 and psi(a, a + 2) > .2
