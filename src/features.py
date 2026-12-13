"""ONE feature function for training and serving, so there is no skew."""
import json
import numpy as np

FEATURES = ["amount","hour","cnt_1h","cnt_24h","sum_24h","cnt_7d","secs_since_last",
            "amt_ratio","new_device","new_counterparty","is_transfer","is_sell"]

def new_state():
    return {"hist": [], "devices": [], "cps": [], "n": 0, "total": 0.0}

def compute_and_update(e, s):
    """Features use only PAST events, then the event is added to the state."""
    ts, amt = e["ts"], e["amount"]
    s["hist"] = [h for h in s["hist"] if ts - h[0] <= 7 * 86400]
    h1 = [a for t, a in s["hist"] if ts - t <= 3600]
    d1 = [a for t, a in s["hist"] if ts - t <= 86400]
    f = [amt, (ts % 86400) / 3600, len(h1), len(d1), sum(d1), len(s["hist"]),
         ts - s["hist"][-1][0] if s["hist"] else 7 * 86400,
         amt / (s["total"] / s["n"]) if s["n"] else 1.0,
         int(s["n"] > 0 and e["device"] not in s["devices"]),
         int(s["n"] > 0 and e["counterparty"] not in s["cps"]),
         int(e["kind"] == "transfer"), int(e["kind"] == "sell")]
    s["hist"].append([ts, amt]); s["n"] += 1; s["total"] += amt
    for key, val in (("devices", e["device"]), ("cps", e["counterparty"])):
        if val not in s[key]:
            s[key] = (s[key] + [val])[-50:]
    return f

def build_offline(df):
    states, X = {}, []
    for e in df.to_dict("records"):
        X.append(compute_and_update(e, states.setdefault(e["user_id"], new_state())))
    return np.array(X, dtype=float), states

class Store:
    """Online state: Redis if a client is given, else memory."""
    def __init__(self, redis=None, prefix="debit"):
        self.r, self.p, self.mem = redis, prefix, {}
    def warm(self, states):
        for u, s in states.items():
            self._put(u, s)
    def _put(self, u, s):
        if self.r: self.r.set(f"{self.p}:{u}", json.dumps(s))
        else: self.mem[u] = json.loads(json.dumps(s))
    def features(self, e):
        u = e["user_id"]
        raw = self.r.get(f"{self.p}:{u}") if self.r else None
        s = json.loads(raw) if raw else self.mem.get(u) or new_state()
        f = compute_and_update(e, s)
        self._put(u, s)
        return f
