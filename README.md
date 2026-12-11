# TRACE-Commerce

**Reliable machine learning for e-commerce | Python · SQL · MLOps**

An independent, AI-assisted engineering portfolio by Ashley Ehlers, translating the generalisability and reproducibility principles of TRACE-Omics into a commercial delivery-risk use case. The central question is not merely whether a model predicts well, but whether its predictions remain useful, reproducible and statistically reliable as populations change.

## Project highlights

- Audited nine Olist relational datasets comprising 99,441 orders; constructed seven point-in-time predictors using SQLite and SQL window functions.
- Benchmarked logistic regression, random forest and gradient boosting on chronological partitions; selected logistic regression by validation average precision.
- Served the frozen model through FastAPI and Docker, with model fingerprinting and automated Windows–Linux inference comparisons.
- Implemented retrospective drift, calibration and operational utility monitoring, including a temporal eligibility audit.
- Executed GoogleSQL in BigQuery Sandbox and verified seven synthetic orders against SQLite.
- Passed 24 local automated tests (11 original, four live cross-platform, eight monitoring, one SQL equivalence). GitHub Actions previously passed on Windows and Ubuntu; check the latest run for the current commit.

[Continuous integration runs](https://github.com/AshleyPy/trace-commerce/actions)

## Architecture

![TRACE-Commerce architecture](docs/architecture.png)

## Results: late-delivery risk

The target is delivery after the promised calendar date, conditional on historically delivered orders meeting eligibility criteria. Predictors are purchase hour, weekday, month, promised days, customer state, prior orders and days since prior purchase. Only strictly earlier purchases contribute to history; simultaneous purchases are handled together.

| Partition | Period | Orders | Late deliveries |
|---|---|---:|---:|
| Training | 2017 | 38,431 | 1,762 |
| Validation | Jan–Mar 2018 | 14,842 | 1,158 |
| Holdout | Apr–Jul 2018 | 20,914 | 810 |

| Holdout metric | Result |
|---|---:|
| AUROC (95% customer-cluster bootstrap CI) | 0.725 (0.707–0.745) |
| Average precision (95% CI) | 0.103 (0.092–0.119) |
| Event prevalence / no-skill AP | 0.0387 |
| Brier score | 0.0362 |
| ECE | 0.0088 |
| Recall at top 10% capacity | 34.7% |
| Lift at top 10% capacity | 3.47× |

Fixed candidate configurations were compared without hyperparameter tuning. The selected model was not refitted or recalibrated after validation. Holdout prevalence had previously been inspected for feasibility; no holdout performance-driven selection was performed. The capacity analysis is retrospective prioritisation, not evidence that interventions prevent delays.

## Monitoring case study

![Temporal monitoring](docs/monitoring.png)

Monthly AUROC varied from 0.674 to 0.828 in months with adequate outcome support. Calibration changed direction, from underprediction to overprediction. July discrimination was withheld because only 13 events were observed. Customer-history drift occurred in every month; this feature was missing in approximately 96–97% of records.

![Temporal eligibility audit](docs/boundary.png)

In July, only 25.2% of the retrospectively eligible delivered orders were retained under the temporal boundary. Excluded orders had a 4.24% late-delivery rate versus 0.84% among retained orders. This demonstrates outcome-associated selection and motivates investigation of outcome maturity and eligibility before retraining. It does not establish that all drift was caused by selection.

## Reproduce locally

From the repository root, create a Python 3.11 environment and install the serving/test dependencies. The original local and container runs used Python 3.11.9.

```bash
python -m pip install -r requirements-delivery.txt
python -m pip install pytest==8.4.2
python -m pytest -v
```

The default suite skips the four opt-in live integration tests. To reproduce the real-data pipeline, obtain the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) separately, subject to its licence and terms, and place the original CSVs in `data/raw/`.

```bash
python -m src.audit_olist
python -m src.assess_olist_targets
python -m src.build_olist_delivery
python -m src.train_olist_delivery
python -m src.evaluate_olist_delivery
python -m src.monitor_olist_delivery
python -m src.audit_monitoring_boundary
```

The training command generates a local trusted model artefact; generated data, individual predictions, models and credentials are not included in this repository. Only load trusted joblib artefacts. For optional retrospective MLflow logging, install MLflow 3.18.1 and run `python -m src.track_olist_delivery` (this imports recorded results rather than retraining).

### Serving and verification

Start the native API in a terminal:

```bash
python -m uvicorn src.delivery_api:app --port 8000
```

In another terminal, after generating the model artefact:

```bash
docker build -f Dockerfile.delivery -t trace-commerce-delivery:0.2 .
docker run --rm -d --name trace-commerce-delivery -p 127.0.0.1:8001:8000 trace-commerce-delivery:0.2
```

Open `http://127.0.0.1:8001/docs` for interactive API documentation. With both services running, use PowerShell:

```powershell
$env:TRACE_INTEGRATION = "1"
python -m pytest -v
```

Three input scenarios produced matching Windows and Linux probabilities within the predefined tolerance, with identical reported model SHA-256 fingerprints.

## BigQuery verification

GoogleSQL feature engineering was executed in a free BigQuery sandbox using seven synthetic orders across three customers. The frozen cloud export is stored under `tests/fixtures/`. The regression test compares the export with SQLite, including simultaneous timestamps, missing history and fractional-day calculations (maximum observed absolute difference: 1.55e-10 days; tolerance: 1e-6 days).

```bash
python -m pytest -v tests/test_bigquery_equivalence.py
```

This verifies the synthetic feature transformation, not real-data cloud equivalence or live Python-to-BigQuery authentication. Historical partitions were avoided in the sandbox after the initial tables returned zero rows.

## Repository map

- `src/` — audit, features, training, evaluation, serving and monitoring
- `sql/` — SQL feature logic
- `tests/` — software and statistical regression tests; synthetic cloud fixture
- `.github/workflows/ci.yml` — Windows and Linux CI
- `Dockerfile.delivery` — real-data model serving image (local artefact required)
- `docs/` — architecture and aggregate results figures

## Limitations and responsible use

This is a research-informed portfolio prototype, not a production system or a validated Mr D model. The Olist dataset is historical and Brazilian; delivery risk is conditional on observed delivered orders, and the temporal eligibility rule introduces selection. Predictor availability at checkout is assumed rather than independently verified. Customer history is left-truncated and customers can recur across partitions. Monitoring thresholds are illustrative; outcome availability is retrospective, and no automatic retraining is performed. Cloud verification is synthetic and CI uses a frozen export. No live cloud deployment or LLM integration is claimed. Figures summarise recorded local outputs, not new analyses.

Data attribution: Olist, Brazilian E-Commerce Public Dataset by Olist (Kaggle; CC BY-NC-SA 4.0 as listed by the publisher). No raw Olist data or model weights are distributed here. Review applicable data and code licensing before reuse.
