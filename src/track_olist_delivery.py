
"""TRACE-Commerce: retrospective MLflow experiment registration."""

import hashlib
import json
import platform
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"

benchmark_path = REPORTS / "olist_delivery_benchmark.json"
evaluation_path = REPORTS / "olist_delivery_evaluation.json"
model_path = ARTIFACTS / "olist_delivery_model.joblib"

with benchmark_path.open(encoding="utf-8") as f:
    benchmark = json.load(f)

with evaluation_path.open(encoding="utf-8") as f:
    evaluation = json.load(f)

model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

mlflow.set_tracking_uri(
    f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
)

mlflow.set_experiment("TRACE-Commerce Delivery Intelligence")


def log_numeric_metrics(prefix, values):
    metrics = {
        f"{prefix}_{key}": float(value)
        for key, value in values.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
    }
    mlflow.log_metrics(metrics)


for algorithm, metrics in benchmark["validation"].items():

    selected = algorithm == benchmark["selected"]

    with mlflow.start_run(run_name=algorithm) as run:

        mlflow.log_params({
            "algorithm": algorithm,
            "seed": benchmark["seed"],
            "feature_count": len(benchmark["features"]),
            "selection_metric": benchmark["selection_metric"],
            "python_training": benchmark["python"],
            "sklearn_training": benchmark["sklearn"],
            "dataset_sha256": benchmark["data_sha256"],
        })

        mlflow.set_tags({
            "framework": "TRACE-Commerce",
            "dataset": "Olist",
            "target": "late_delivery",
            "selected": str(selected).lower(),
            "run_type": "retrospective_import",
            "retrained": "false",
            "deployment_status": "local_prototype",
            "tracking_platform": platform.platform(),
        })

        log_numeric_metrics("validation", metrics)

        mlflow.log_artifact(
            str(benchmark_path),
            artifact_path="reports"
        )

        if selected:

            log_numeric_metrics(
                "holdout", benchmark["holdout"]
            )

            mlflow.log_metric(
                "holdout_ece", evaluation["ece"]
            )

            for metric, interval in (
                evaluation["bootstrap"]["intervals"].items()
            ):
                mlflow.log_metric(
                    f"holdout_{metric}_ci_lower", interval[0]
                )
                mlflow.log_metric(
                    f"holdout_{metric}_ci_upper", interval[1]
                )

            for scenario in evaluation["capacity"]:
                prefix = f"top_{int(scenario['fraction'] * 100)}pct"
                log_numeric_metrics(prefix, scenario)

            mlflow.log_param("model_sha256", model_hash)

            mlflow.log_artifact(
                str(model_path),
                artifact_path="model"
            )

            mlflow.log_artifact(
                str(evaluation_path),
                artifact_path="reports"
            )

            for filename in [
                "olist_delivery_segments.csv",
                "olist_delivery_calibration.csv",
                "olist_delivery_design.json",
                "olist_manifest.csv",
            ]:
                path = REPORTS / filename
                if path.exists():
                    mlflow.log_artifact(
                        str(path), artifact_path="reports"
                    )

        print(
            f"Logged {algorithm} | "
            f"selected={selected} | "
            f"run_id={run.info.run_id}"
        )

print("TRACE-Commerce experiment registration complete.")
print(f"Model SHA-256: {model_hash}")
print("No model retraining performed.")
