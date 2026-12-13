# Real-Time Fraud Detection for Debit Card and Crypto Transactions

An end-to-end fraud detection pipeline: feature engineering, model comparison, streaming scoring and drift checks.

> **Note:** All data is simulated. The results show that the pipeline works, not how it would perform on real fraud.

## Highlights
- One feature function shared by training and live scoring, to avoid training-serving skew
- Time-based train, validation and test split (60/20/20)
- Logistic regression, LightGBM, XGBoost and a small transformer
- Three decisions: APPROVE, REVIEW and BLOCK, with reason codes
- Streaming with Redis Streams and a FastAPI scoring service
- Drift detection using the Population Stability Index (PSI)

## Architecture
```
Simulator -> Feature engine -> Model training (tracked in MLflow)
                                     |
Transactions -> Redis Stream -> Features -> Model -> Decision
                                     |
                                Drift checks
```

## Data
About 92,000 simulated transactions each for debit and crypto, from 1,500 users over 60 days. Fraud (about 2%) is injected as account takeover bursts: several quick transactions, often from a new device.

## Features
`amount`, `hour`, `cnt_1h`, `cnt_24h`, `sum_24h`, `cnt_7d`, `secs_since_last`, `amt_ratio`, `new_device`, `new_counterparty`, `is_transfer`, `is_sell`

Only past transactions are used, to prevent data leakage.

## Results (test set, simulated data)

| Metric | Debit (XGBoost) | Crypto (XGBoost) |
|---|---|---|
| PR-AUC | 0.975 | 0.974 |
| Recall | 99.4% | 98.9% |
| Precision | 49.2% | 53.3% |
| False positive rate | 1.9% | 1.8% |

- Debit transformer PR-AUC: 0.982
- Stream processing latency (p99): [3.67ms] ms in Google Colab

## Run in Google Colab
Upload `fraud_detection_colab.ipynb` and choose **Runtime > Run all**.

## Run locally
Requires Python and a Redis server running on `localhost`.

```bash
pip install -r requirements.txt
python run.py                 # train both models
python -m pytest -q           # run tests
uvicorn --factory src.api:create_app --port 8000
```

Example request:

```bash
curl -X POST http://localhost:8000/score/debit \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "ts": 1000, "amount": 250, "device": "new", "counterparty": "shop"}'
```

## Project structure
```
├── src/
│   ├── data.py         # transaction simulator
│   ├── features.py     # shared feature logic and state store
│   ├── train.py        # training, thresholds, scoring
│   ├── sequence.py     # transformer model
│   ├── api.py          # FastAPI service
│   ├── stream.py       # Redis Stream replay and latency
│   └── monitor.py      # PSI drift checks
├── tests/
├── run.py
├── requirements.txt
├── Dockerfile          # not yet verified
└── docker-compose.yml  # not yet verified
```

## Limitations
- Simulated fraud patterns are easier to detect than real ones
- Labels are available instantly; real chargebacks can take weeks
- State updates are not atomic across multiple workers

## Next steps
- Evaluate on public datasets such as Sparkov and IEEE-CIS
- Verify the Docker build and CI workflow
- Tune thresholds using business cost
