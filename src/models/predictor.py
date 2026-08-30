from pathlib import Path
from typing import Dict, List

import pandas as pd
import joblib


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "recovery_probability_model.joblib"
)


ACTIONS = [
    "retry_now",
    "retry_later",
    "payment_link",
    "human_escalation",
    "stop",
]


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
    "action",
]


# ============================================================
# RECOVERY PREDICTOR
# ============================================================

class RecoveryPredictor:
    """
    Loads the trained recovery model and predicts:

        P(recovery | context, action)

    for individual events or batches of events.
    """

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
    ):

        if not model_path.exists():

            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Run train.py before using RecoveryPredictor."
            )

        self.model = joblib.load(
            model_path
        )

    # ========================================================
    # PREPARE ONE EVENT FOR ONE ACTION
    # ========================================================

    def _create_action_row(
        self,
        event: Dict,
        action: str,
    ) -> pd.DataFrame:

        row = event.copy()

        row["action"] = action

        return pd.DataFrame(
            [row],
            columns=FEATURES
        )

    # ========================================================
    # PREDICT ONE ACTION
    # ========================================================

    def predict_action(
        self,
        event: Dict,
        action: str,
    ) -> float:

        row = self._create_action_row(
            event,
            action
        )

        probability = (
            self.model
            .predict_proba(row)[0][1]
        )

        return float(
            probability
        )

    # ========================================================
    # PREDICT ALL ACTIONS FOR ONE EVENT
    # ========================================================

    def predict_all(
        self,
        event: Dict,
    ) -> Dict[str, float]:

        predictions = {}

        for action in ACTIONS:

            # Stop means no recovery intervention.
            if action == "stop":

                predictions[action] = 0.0

            else:

                predictions[action] = (
                    self.predict_action(
                        event,
                        action
                    )
                )

        return predictions

    # ========================================================
    # BATCH PREDICTION
    # ========================================================

    def predict_all_batch(
        self,
        events: List[Dict],
    ) -> List[Dict[str, float]]:
        """
        Predict recovery probabilities for many events
        efficiently using batch inference.

        Instead of calling the model separately for every
        event/action combination, all predictions are prepared
        into one DataFrame and sent to the model together.

        Returns:

            [
                {
                    "retry_now": 0.42,
                    "retry_later": 0.81,
                    "payment_link": 0.67,
                    "human_escalation": 0.55,
                    "stop": 0.0
                },
                ...
            ]
        """

        if not events:
            return []

        # ----------------------------------------------------
        # Build prediction rows
        # ----------------------------------------------------

        rows = []

        event_action_map = []

        for event_index, event in enumerate(events):

            for action in ACTIONS:

                # Stop does not require ML prediction.
                if action == "stop":
                    continue

                row = event.copy()

                row["action"] = action

                rows.append(row)

                event_action_map.append(
                    (
                        event_index,
                        action
                    )
                )

        # ----------------------------------------------------
        # Convert all rows into one DataFrame
        # ----------------------------------------------------

        prediction_df = pd.DataFrame(
            rows,
            columns=FEATURES
        )

        # ----------------------------------------------------
        # BATCH MODEL PREDICTION
        # ----------------------------------------------------

        probabilities = (
            self.model
            .predict_proba(
                prediction_df
            )[:, 1]
        )

        # ----------------------------------------------------
        # Prepare output structure
        # ----------------------------------------------------

        predictions = [

            {
                action: 0.0
                for action in ACTIONS
            }

            for _ in events
        ]

        # ----------------------------------------------------
        # Put probabilities back into the correct event
        # ----------------------------------------------------

        for (
            event_action,
            probability
        ) in zip(
            event_action_map,
            probabilities
        ):

            event_index, action = (
                event_action
            )

            predictions[event_index][action] = (
                float(probability)
            )

        return predictions


# ============================================================
# LOCAL TEST
# ============================================================

if __name__ == "__main__":

    predictor = RecoveryPredictor()

    test_event = {

        "customer_id":
            100001,

        "subscription_amount":
            10_000,

        "tenure_months":
            18,

        "payment_method":
            "card",

        "historical_success_rate":
            0.86,

        "historical_failures":
            1,

        "previous_recovery_rate":
            0.72,

        "engagement_score":
            0.68,

        "failure_reason":
            "temporary_bank_decline",

        "days_since_failure":
            1,

        "previous_retry_count":
            1,

        "system_status":
            "normal",
    }

    # --------------------------------------------------------
    # SINGLE EVENT TEST
    # --------------------------------------------------------

    predictions = (
        predictor.predict_all(
            test_event
        )
    )

    print()
    print("=" * 60)
    print("SINGLE EVENT PREDICTIONS")
    print("=" * 60)

    for action, probability in (
        predictions.items()
    ):

        print(
            f"{action:<20}"
            f"{probability:.2%}"
        )

    # --------------------------------------------------------
    # BATCH TEST
    # --------------------------------------------------------

    test_events = [
        test_event,
        test_event.copy(),
        test_event.copy(),
    ]

    batch_predictions = (
        predictor.predict_all_batch(
            test_events
        )
    )

    print()
    print("=" * 60)
    print("BATCH PREDICTION TEST")
    print("=" * 60)

    print(
        f"Events processed: "
        f"{len(batch_predictions)}"
    )

    for index, prediction in enumerate(
        batch_predictions,
        start=1
    ):

        print()
        print(
            f"Event {index}:"
        )

        for action, probability in (
            prediction.items()
        ):

            print(
                f"  {action:<18}"
                f"{probability:.2%}"
            )

    print()
    print(
        "BATCH PREDICTION TEST COMPLETE"
    )