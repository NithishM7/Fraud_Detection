"""Replay test events through a Redis Stream and measure latency."""
import json, time, numpy as np, redis
from .features import Store, build_offline
from .train import split, score

def run(df, bundle, product="debit", n=1000):
    r = redis.Redis(decode_responses=True)
    r.flushdb()                                   # demo only: wipes this Redis DB
    _, _, te = split(len(df))
    store = Store(r, product)
    store.warm(build_offline(df.iloc[:te.start])[1])
    for e in df.iloc[te].head(n).to_dict("records"):
        r.xadd("txns", {"data": json.dumps(e)})
    r.xgroup_create("txns", "scorers", id="0")
    lat, counts, caught = [], {}, 0
    while batch := r.xreadgroup("scorers", "worker-1", {"txns": ">"}, count=100):
        for msg_id, msg in batch[0][1]:
            t = time.perf_counter()
            e = json.loads(msg["data"])
            out = score(bundle, store.features(e))
            r.xack("txns", "scorers", msg_id)
            lat.append((time.perf_counter() - t) * 1000)
            counts[out["decision"]] = counts.get(out["decision"], 0) + 1
            if out["decision"] != "APPROVE" and e["is_fraud"]:
                caught += 1
                if caught <= 3: print("ALERT", e["txn_id"], out)
    print("decisions:", counts)
    print(f"processing latency p50={np.percentile(lat,50):.2f}ms p99={np.percentile(lat,99):.2f}ms")
