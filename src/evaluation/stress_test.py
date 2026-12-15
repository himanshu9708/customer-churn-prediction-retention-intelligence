"""Sensitivity checks on the same snapshot. No serving artifacts are changed."""
import pandas as pd
from sklearn.pipeline import Pipeline

from src.evaluation.audit import OUTPUT
from src.evaluation.diagnostics import scores
from src.models.train_models import build_models, build_preprocessor, load_data, split_data


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    remaining = ["Gender", "Tenure", "Usage Frequency", "Subscription Type",
                 "Last Interaction", "tenure_band", "usage_per_tenure", "usage_frequency_band"]
    rows = []
    experiments = [("without_five_inputs", remaining, None)]
    for seed in [42, 17, 99, 123, 521]:
        experiments.append((f"shuffled_labels_{seed}", X.columns, seed))
    for label, columns, seed in experiments:
        train = X_train[columns]
        target = y_train
        if seed is not None:
            target = y_train.sample(frac=1, random_state=seed).to_numpy()
        estimator = build_models()["xgboost"]
        estimator.set_params(n_jobs=3)
        model = Pipeline([
            ("preprocessor", build_preprocessor(train)),
            ("model", estimator),
        ])
        model.fit(train, target)
        p = model.predict_proba(X_test[columns])[:, 1]
        rows.append({"experiment": label, **scores(y_test, p)})
        print(rows[-1], flush=True)

    OUTPUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "stress_test.csv", index=False)


if __name__ == "__main__":
    main()
