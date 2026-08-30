import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

EVENTS_FILE = DATA_DIR / "revenue_events.csv"
OUTCOMES_FILE = DATA_DIR / "action_outcomes.csv"

MODEL_FILE = MODEL_DIR / "recovery_probability_model.joblib"
METRICS_FILE = MODEL_DIR / "model_metrics.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data():

    print("Loading data...")

    events = pd.read_csv(EVENTS_FILE)
    outcomes = pd.read_csv(OUTCOMES_FILE)

    print(f"Revenue events loaded: {len(events):,}")
    print(f"Action outcomes loaded: {len(outcomes):,}")

    return events, outcomes


# ============================================================
# 2. PREPARE MODEL DATA
# ============================================================

def prepare_data(events, outcomes):

    # Join decision-time customer/event information
    # with the realized outcome.
    df = outcomes.merge(
        events,
        on="customer_id",
        how="left"
    )

    return df


# ============================================================
# 3. SPLIT WITHOUT DATA LEAKAGE
# ============================================================

def split_data(df):

    # IMPORTANT:
    #
    # Each customer has multiple action rows.
    #
    # We therefore split by customer_id first.
    #
    # If we randomly split rows, the same customer could
    # appear in both training and test data.
    #
    # That would create data leakage.

    customer_ids = df["customer_id"].unique()

    train_ids, test_ids = train_test_split(
        customer_ids,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_df = df[
        df["customer_id"].isin(train_ids)
    ].copy()

    test_df = df[
        df["customer_id"].isin(test_ids)
    ].copy()

    return train_df, test_df


# ============================================================
# 4. DEFINE FEATURES
# ============================================================

FEATURES = [

    "subscription_amount",

    "tenure_months",

    "payment_method",

    "historical_success_rate",

    "historical_failures",

    "previous_recovery_rate",

    "engagement_score",

    "failure_reason",

    "days_since_failure",

    "previous_retry_count",

    "system_status",

    # The proposed action is an input.
    # We want to predict:
    #
    # P(recovery | customer context, action)
    "action"
]


TARGET = "recovered"


CATEGORICAL_FEATURES = [

    "payment_method",

    "failure_reason",

    "system_status",

    "action"
]


NUMERIC_FEATURES = [

    "subscription_amount",

    "tenure_months",

    "historical_success_rate",

    "historical_failures",

    "previous_recovery_rate",

    "engagement_score",

    "days_since_failure",

    "previous_retry_count"
]


# ============================================================
# 5. BUILD MODEL
# ============================================================

def build_model():

    preprocessing = ColumnTransformer(

        transformers=[

            (
                "categorical",

                OneHotEncoder(
                    handle_unknown="ignore"
                ),

                CATEGORICAL_FEATURES
            ),

            (
                "numeric",

                "passthrough",

                NUMERIC_FEATURES
            )
        ]
    )


    model = RandomForestClassifier(

        n_estimators=300,

        max_depth=12,

        min_samples_leaf=8,

        class_weight="balanced",

        random_state=RANDOM_STATE,

        n_jobs=-1
    )


    pipeline = Pipeline([

        (
            "preprocessing",
            preprocessing
        ),

        (
            "model",
            model
        )
    ])


    return pipeline


# ============================================================
# 6. EVALUATE MODEL
# ============================================================

def evaluate_model(model, test_df):

    X_test = test_df[FEATURES]

    y_test = test_df[TARGET]

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= 0.50
    ).astype(int)


    metrics = {

        "ROC_AUC":
            roc_auc_score(
                y_test,
                probabilities
            ),

        "PR_AUC":
            average_precision_score(
                y_test,
                probabilities
            ),

        "Precision":
            precision_score(
                y_test,
                predictions,
                zero_division=0
            ),

        "Recall":
            recall_score(
                y_test,
                predictions,
                zero_division=0
            ),

        "F1":
            f1_score(
                y_test,
                predictions,
                zero_division=0
            ),

        "Brier_Score":
            brier_score_loss(
                y_test,
                probabilities
            )
    }


    return metrics


# ============================================================
# 7. TRAIN
# ============================================================

def main():

    print()
    print("=" * 60)
    print("ADAPTIVE REVENUE RECOVERY")
    print("Recovery Probability Model")
    print("=" * 60)
    print()


    # Load
    events, outcomes = load_data()


    # Prepare
    df = prepare_data(
        events,
        outcomes
    )


    print(
        f"Combined modeling rows: "
        f"{len(df):,}"
    )


    # Split
    train_df, test_df = split_data(df)


    print(
        f"Training rows: "
        f"{len(train_df):,}"
    )

    print(
        f"Test rows: "
        f"{len(test_df):,}"
    )


    # Build
    model = build_model()


    # Train
    print()
    print("Training Random Forest...")

    model.fit(
        train_df[FEATURES],
        train_df[TARGET]
    )


    print("Training complete!")


    # Evaluate
    print()
    print("Evaluating on held-out test data...")

    metrics = evaluate_model(
        model,
        test_df
    )


    print()
    print("-" * 60)
    print("MODEL PERFORMANCE")
    print("-" * 60)


    for metric, value in metrics.items():

        print(
            f"{metric:<20} "
            f"{value:.4f}"
        )


    # Save model
    joblib.dump(
        model,
        MODEL_FILE
    )


    # Save metrics
    metrics_df = pd.DataFrame(
        [metrics]
    )

    metrics_df.to_csv(
        METRICS_FILE,
        index=False
    )


    print()
    print("Model saved:")
    print(MODEL_FILE)

    print()
    print("Metrics saved:")
    print(METRICS_FILE)

    print()
    print("MODEL TRAINING COMPLETE")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()