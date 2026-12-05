"""Train the final loan-approval model and save it to model.bin.

Usage:
    uv run python train.py [--data Loan.csv] [--output model.bin]
"""

from __future__ import annotations

import argparse
import pickle

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import TARGET, load_data, prepare_features

# Best parameter from the tuning in notebook.ipynb (section 4.2)
C = 10
SEED = 1


def build_model(c: float = C):
    return make_pipeline(
        DictVectorizer(sparse=False),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=5000),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="Loan.csv")
    parser.add_argument("--output", default="model.bin")
    args = parser.parse_args()

    df = load_data(args.data)
    df_full_train, df_test = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df[TARGET]
    )

    X_full_train = prepare_features(df_full_train).to_dict(orient="records")
    X_test = prepare_features(df_test).to_dict(orient="records")
    y_full_train = df_full_train[TARGET].values
    y_test = df_test[TARGET].values

    print(f"Training logistic regression (C={C}) on {len(df_full_train)} rows")
    model = build_model().fit(X_full_train, y_full_train)

    test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"Test AUC: {test_auc:.4f}")

    # Refit on all data for the deployed model
    model = build_model().fit(
        prepare_features(df).to_dict(orient="records"), df[TARGET].values
    )
    with open(args.output, "wb") as f_out:
        pickle.dump(model, f_out)
    print(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()
