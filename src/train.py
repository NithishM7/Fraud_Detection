import os, joblib, mlflow, numpy as np, lightgbm as lgb, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, precision_score, recall_score
from .features import build_offline, FEATURES

def split(n):                      # by time: 60% train, 20% valid, 20% test
    return slice(0, int(.6*n)), slice(int(.6*n), int(.8*n)), slice(int(.8*n), n)

def report(y, p, thr, amount):
    pred = p >= thr
    return {"pr_auc": average_precision_score(y, p),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "fpr": float(pred[y == 0].mean()),
            "fraud_value_caught": float(amount[pred & (y == 1)].sum()),
            "fraud_value_missed": float(amount[~pred & (y == 1)].sum())}

def train(df, product="debit"):
    os.makedirs("models", exist_ok=True)
    X, _ = build_offline(df); y = df.is_fraud.values
    tr, va, te = split(len(df))
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "lightgbm": lgb.LGBMClassifier(n_estimators=200, learning_rate=.03, num_leaves=31,
                                       min_child_samples=50, verbose=-1),
        "xgboost": xgb.XGBClassifier(n_estimators=200, learning_rate=.05, max_depth=5,
                                     eval_metric="aucpr")}
    mlflow.set_tracking_uri("sqlite:///mlflow.db"); mlflow.set_experiment(product)
    scores = {}
    for name, m in models.items():
        m.fit(X[tr], y[tr])
        scores[name] = average_precision_score(y[va], m.predict_proba(X[va])[:, 1])
        with mlflow.start_run(run_name=name):
            mlflow.log_metric("valid_pr_auc", scores[name])
        print(f"{product:7s} {name:9s} valid PR-AUC={scores[name]:.3f}")
    best = max(["lightgbm", "xgboost"], key=scores.get)   # logreg is only the baseline
    m = models[best]
    legit = m.predict_proba(X[va])[:, 1][y[va] == 0]
    block, review = np.quantile(legit, .995), np.quantile(legit, .98)
    metrics = report(y[te], m.predict_proba(X[te])[:, 1], review, df.amount.values[te])
    print(best, "TEST:", {k: round(float(v), 4) for k, v in metrics.items()})
    bundle = {"model": m, "name": best, "block": float(block), "review": float(review),
              "train_X": X[tr], "features": FEATURES}
    joblib.dump(bundle, f"models/{product}.joblib")
    return bundle

def score(bundle, f):
    x = np.array([f])
    m = bundle["model"]
    p = float(m.predict_proba(x)[0, 1])
    if bundle["name"] == "lightgbm":
        c = m.booster_.predict(x, pred_contrib=True)[0][:-1]
    else:
        c = m.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0][:-1]
    decision = "BLOCK" if p >= bundle["block"] else "REVIEW" if p >= bundle["review"] else "APPROVE"
    reasons = [FEATURES[i] for i in np.argsort(c)[::-1][:3] if c[i] > 0]
    return {"score": round(p, 4), "decision": decision, "reasons": reasons}
