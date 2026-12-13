"""Simulated debit and crypto events (synthetic: say so on your resume)."""
import numpy as np, pandas as pd

def simulate(product="debit", n_users=1500, days=60, seed=42):
    rng = np.random.default_rng(seed + (product == "crypto"))
    end, rows = days * 86400, []
    def add(u, ts, amt, dev, cp, kind, y):
        rows.append((u, int(ts), round(float(amt), 2), dev, cp, kind, y))
    kinds = ["buy", "sell", "transfer"] if product == "crypto" else ["purchase"]
    for u in range(n_users):
        base = rng.lognormal(3.5, .7)
        for ts in rng.uniform(0, end, rng.poisson(days)):
            dev = f"d{u}" if rng.random() > .03 else f"d{u}-{rng.integers(5)}"
            cp = f"c{rng.integers(8)+u}" if rng.random() > .1 else f"c{rng.integers(5000)}"
            add(u, ts, base * rng.lognormal(0, .6), dev, cp, rng.choice(kinds), 0)
        if rng.random() < .2:                      # account takeover burst
            ts = rng.uniform(5 * 86400, end - 3600)
            dev = f"x{rng.integers(10**6)}" if rng.random() < .8 else f"d{u}"
            for _ in range(rng.integers(3, 9)):
                ts += rng.exponential(240)
                kind = "transfer" if product == "crypto" and rng.random() < .7 else rng.choice(kinds)
                add(u, ts, base * rng.lognormal(.8, .8), dev, f"m{rng.integers(300)}", kind, 1)
    df = pd.DataFrame(rows, columns=["user_id","ts","amount","device","counterparty","kind","is_fraud"])
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    df.insert(0, "txn_id", np.arange(len(df)))
    return df

def load_sparkov(path):
    """Optional: Kaggle Sparkov CSV mapped to the same schema (no device field)."""
    r = pd.read_csv(path)
    df = pd.DataFrame({"user_id": r.cc_num, "ts": r.unix_time, "amount": r.amt, "device": "na",
                       "counterparty": r.merchant, "kind": "purchase", "is_fraud": r.is_fraud})
    df = df.sort_values("ts").reset_index(drop=True)
    df.insert(0, "txn_id", np.arange(len(df)))
    return df
