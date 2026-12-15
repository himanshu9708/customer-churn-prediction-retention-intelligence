# Churn API

## Local setup

From the project root, activate the environment and start one worker.

```bash
source .venv/bin/activate
python scripts/setup_api_key.py
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The setup script keeps an existing key. On a fresh setup it generates a random key in the ignored local `.env` file. Open http://127.0.0.1:8000/docs and choose **Authorize**. Enter only the value of `API_KEY` in the X-API-Key field. Restart the worker after changing settings. The dashboard scores locally. Its API monitoring view reads the key server-side for the metrics request.

| Method | Path | Access | Purpose |
|---|---|---|---|
| GET | /health | Public | Process liveness |
| GET | /ready | Public | Key configured and model loadable |
| POST | /api/v1/predict | Key | One prediction and retention recommendation |
| POST | /api/v1/predict/batch | Key | Ordered list of predictions |
| POST | /api/v1/explain | Key | XGBoost feature contributions in log-odds |
| GET | /api/v1/model/info | Key | Model name, features and explanation availability |
| GET | /metrics | Key | Process counters and mean request duration |

## Example client

Run from the project root in a second activated terminal.

```python
import httpx
from src.config.settings import API_KEY

customer = {
    "age": 30, "gender": "Female", "tenure": 39, "usage_frequency": 14,
    "support_calls": 5, "payment_delay": 18, "subscription_type": "Standard",
    "contract_length": "Annual", "total_spend": 932.0, "last_interaction": 17,
}
with httpx.Client(base_url="http://127.0.0.1:8000", headers={"X-API-Key": API_KEY}) as client:
    response = client.post("/api/v1/predict/batch", json={"customers": [customer]})
    response.raise_for_status()
    print(response.json())
```

For prediction or explanation, pass the customer object directly. Send whole numbers for counts and age, and a finite nonnegative number for spend. Age is limited to 0–120. Categories match the training schema. Unknown fields are rejected. Batches accept 1–100 customers and fail together if any entry is invalid. SHAP contributions plus the baseline give the log-odds of churn. Recommendations come from separate rules.

## Operations

- The worker loads the model at startup and refreshes it when its filename or modification time changes. The API retries after a missing model becomes available.
- Set `API_REQUESTS_PER_MINUTE` to a positive integer. The default is 60 protected requests per client IP per fixed minute per worker. A batch counts as one request. Probes are exempt.
- HTTP 401 indicates a missing or invalid client key, 422 invalid data, 429 rate limiting with Retry-After, 500 an internal failure and 503 a missing configuration or unavailable model.
- Each response carries X-Request-ID and X-Response-Time-Ms. Application logs go to the Uvicorn console as JSON messages with request IDs, route templates, status, duration, model and customer count. Submitted features, keys and individual predictions are excluded. Metrics count scoring operations including explanations and reset on restart.
- The shared key does not provide individual user accounts. Interactive docs and probes are public. The Streamlit UI has no login. Keep local services on loopback. Before external deployment, configure TLS, managed credentials, shared rate limits, request size limits, trusted proxy settings and centralized logs.
