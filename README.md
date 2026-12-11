# TRACE-Commerce
A Python portfolio prototype translating TRACE-Omics principles to repeat-purchase prediction. Not affiliated with Mr D or Takealot.

## Quick start
Python 3.11 recommended. Run from repository root:
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m src.pipeline
uvicorn src.api:app --port 8000
```
Open http://localhost:8000/docs and try POST /predict with `{"recency":5,"frequency":4,"monetary":300,"tenure":90}`.

## Design
Predict any repeat order in the 30 days following a cutoff, among customers observed before that cutoff. Features use only earlier orders. Training snapshots, model-selection validation and final out-of-time evaluation have non-overlapping label windows. Customers may recur across dates (existing-customer prediction, not new-customer generalisation). Logistic regression, random forest and histogram gradient boosting are compared by validation AUROC; the winner is refitted on development snapshots and tested once. Report includes AUROC, AUPRC, Brier score, segment results and standardised mean shifts. No hyperparameter search or post-hoc calibration is implemented. Brier score alone does not establish calibration. Repeated customer observations are dependent; uncertainty intervals are not provided.

## Real-data adapter
Supply `python -m src.pipeline --csv orders.csv` with customer_id, unique order_id, timestamp (UTC), amount (non-negative order total). Aggregate line items, remove cancellations and confirm complete observation windows first. Adjust config.json dates to the dataset; verify coverage independently. The default is deterministic synthetic data, not actual commercial evidence. SQL template in sql/features.sql is untested on BigQuery.

## Optional integrations
`pip install mlflow` then `python -m src.pipeline --mlflow` logs the selected model and results locally (integration not tested here). After training, `docker build -t trace-commerce .` and `docker run --rm -p 8000:8000 trace-commerce`. Docker and hosted CI have not been executed here. Only load trusted joblib artifacts. The API expects precomputed features and is a local serving prototype, not a production service. Production work includes authentication, online feature consistency, monitoring, load testing and cloud infrastructure.

## Next steps
Use a licensed public transactional dataset, lock dependencies, add calibration plots and customer-cluster bootstrap, integrate a feature store, CI integration tests, and deployment monitoring. Do not claim commercial impact from synthetic results.
