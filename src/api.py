import os, joblib, redis
from fastapi import FastAPI
from pydantic import BaseModel, Field
from .features import Store
from .train import score

class Txn(BaseModel):
    user_id: int
    ts: int
    amount: float = Field(gt=0)
    device: str
    counterparty: str
    kind: str = "purchase"

def create_app(use_redis=True):
    app = FastAPI(title="Fraud scorer")
    bundles = {p: joblib.load(f"models/{p}.joblib") for p in ("debit", "crypto")}
    r = redis.Redis(host=os.getenv("REDIS_HOST", "localhost"), decode_responses=True) if use_redis else None
    stores = {p: Store(r, p) for p in bundles}
    @app.post("/score/{product}")
    def predict(product: str, txn: Txn):
        if product not in bundles:
            return {"error": "product must be debit or crypto"}
        return score(bundles[product], stores[product].features(txn.model_dump()))
    return app
