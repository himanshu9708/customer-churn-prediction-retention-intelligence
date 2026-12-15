from scripts import run_pipeline


def test_pipeline_builds_features_before_training(monkeypatch):
    steps = []
    monkeypatch.setattr(run_pipeline, "run", steps.append)
    run_pipeline.main()
    assert steps == [
        "src.data.run_ingestion",
        "src.data.run_cleaning",
        "src.features.build_features",
        "src.models.train_models",
        "src.evaluation.evaluate_models",
        "src.retention.retention_engine",
    ]


def test_split_keeps_customers_separate():
    import pandas as pd
    from src.models.train_models import split_data

    X = pd.DataFrame({"Age": range(20, 70)})
    y = pd.Series([0, 1] * 25)
    train, test, labels, targets = split_data(X, y)
    assert len(train) == 40 and len(test) == 10
    assert train.index.intersection(test.index).empty
    assert labels.mean() == targets.mean() == .5
    assert test.index.equals(split_data(X, y)[1].index)


def test_evaluation_includes_threshold_and_scores_once():
    import numpy as np
    from src.models.train_models import evaluate_model

    class ExampleModel:
        def predict_proba(self, rows):
            return np.array([[.8, .2], [.5, .5]])

    metrics, predictions = evaluate_model(ExampleModel(), [[1], [2]], [0, 1])
    assert predictions.tolist() == [0, 1]
    assert metrics["accuracy"] == 1
