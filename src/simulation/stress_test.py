import numpy as np
import pandas as pd

from src.models.predictor import RecoveryPredictor
from src.decision.ev_optimizer import EVOptimizer
from src.decision.policy_engine import PolicyEngine

from src.simulation.experiment import (
    load_data,
    create_outcome_lookup,
    evaluate_action,
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42


ACTIONS = [
    "retry_now",
    "retry_later",
    "payment_link",
    "human_escalation",
    "stop",
]


# ============================================================
# BASE ECONOMICS
# ============================================================

BASE_ACTION_COST = {
    "retry_now": 2.0,
    "retry_later": 2.0,
    "payment_link": 1.0,
    "human_escalation": 100.0,
    "stop": 0.0,
}


BASE_FRICTION_COST = {
    "retry_now": 1.0,
    "retry_later": 1.0,
    "payment_link": 3.0,
    "human_escalation": 8.0,
    "stop": 0.0,
}


# ============================================================
# MODEL FEATURES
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
    "action",
]


# ============================================================
# STRESS SCENARIOS
# ============================================================

SCENARIOS = {

    # --------------------------------------------------------
    # Baseline
    # --------------------------------------------------------

    "normal": {
        "noise": 0.00,
        "action_probability_multipliers": {},
        "action_cost_multiplier": 1.00,
        "friction_cost_multiplier": 1.00,
    },

    # --------------------------------------------------------
    # Independent prediction uncertainty
    # --------------------------------------------------------

    "prediction_noise_10": {
        "noise": 0.10,
        "action_probability_multipliers": {},
        "action_cost_multiplier": 1.00,
        "friction_cost_multiplier": 1.00,
    },

    "prediction_noise_20": {
        "noise": 0.20,
        "action_probability_multipliers": {},
        "action_cost_multiplier": 1.00,
        "friction_cost_multiplier": 1.00,
    },

    # --------------------------------------------------------
    # Payment link becomes less effective
    # --------------------------------------------------------

    "payment_link_degradation": {
        "noise": 0.00,
        "action_probability_multipliers": {
            "payment_link": 0.70,
        },
        "action_cost_multiplier": 1.00,
        "friction_cost_multiplier": 1.00,
    },

    # --------------------------------------------------------
    # Retry later becomes less effective
    # --------------------------------------------------------

    "retry_later_degradation": {
        "noise": 0.00,
        "action_probability_multipliers": {
            "retry_later": 0.70,
        },
        "action_cost_multiplier": 1.00,
        "friction_cost_multiplier": 1.00,
    },

    # --------------------------------------------------------
    # Economic shock
    # --------------------------------------------------------

    "high_action_cost": {
        "noise": 0.00,
        "action_probability_multipliers": {},
        "action_cost_multiplier": 2.00,
        "friction_cost_multiplier": 1.00,
    },

    "high_friction": {
        "noise": 0.00,
        "action_probability_multipliers": {},
        "action_cost_multiplier": 1.00,
        "friction_cost_multiplier": 2.00,
    },

    # --------------------------------------------------------
    # Combined worst-case scenario
    # --------------------------------------------------------

    "worst_case": {
        "noise": 0.20,
        "action_probability_multipliers": {
            "payment_link": 0.70,
            "retry_later": 0.70,
        },
        "action_cost_multiplier": 2.00,
        "friction_cost_multiplier": 2.00,
    },
}


# ============================================================
# BATCH PREDICTION
# ============================================================

def batch_predict(
    events: pd.DataFrame,
    predictor: RecoveryPredictor,
) -> pd.DataFrame:

    records = []

    event_records = events.to_dict(
        orient="records"
    )

    total_rows = (
        len(event_records)
        * len(ACTIONS)
    )

    print(
        f"  Creating {total_rows:,} prediction rows..."
    )

    for event in event_records:

        for action in ACTIONS:

            row = event.copy()

            row["action"] = action

            records.append(row)

    prediction_columns = [
        "customer_id"
    ] + FEATURES

    prediction_df = pd.DataFrame(
        records,
        columns=prediction_columns
    )

    print(
        "  Running one batch model prediction..."
    )

    probabilities = (
        predictor.model
        .predict_proba(
            prediction_df[FEATURES]
        )[:, 1]
    )

    prediction_df["probability"] = (
        probabilities
    )

    # STOP means no recovery intervention.
    prediction_df.loc[
        prediction_df["action"] == "stop",
        "probability"
    ] = 0.0

    return prediction_df


# ============================================================
# APPLY STRESS TO PREDICTIONS
# ============================================================

def apply_probability_stress(
    predictions: pd.DataFrame,
    scenario: dict,
) -> pd.DataFrame:

    stressed = predictions.copy()

    # --------------------------------------------------------
    # Independent prediction noise
    #
    # Each prediction gets its own perturbation.
    # This is different from multiplying every action
    # by the same number.
    # --------------------------------------------------------

    noise = scenario["noise"]

    if noise > 0:

        rng = np.random.default_rng(
            RANDOM_STATE
        )

        random_factors = rng.uniform(
            1.0 - noise,
            1.0 + noise,
            size=len(stressed)
        )

        stressed["probability"] = (
            stressed["probability"]
            * random_factors
        )

    # --------------------------------------------------------
    # Action-specific degradation
    # --------------------------------------------------------

    multipliers = (
        scenario[
            "action_probability_multipliers"
        ]
    )

    for action, multiplier in (
        multipliers.items()
    ):

        mask = (
            stressed["action"]
            == action
        )

        stressed.loc[
            mask,
            "probability"
        ] = (
            stressed.loc[
                mask,
                "probability"
            ]
            * multiplier
        )

    # --------------------------------------------------------
    # Keep probabilities valid
    # --------------------------------------------------------

    stressed["probability"] = (
        stressed["probability"]
        .clip(
            lower=0.0,
            upper=1.0
        )
    )

    # STOP remains zero.
    stressed.loc[
        stressed["action"] == "stop",
        "probability"
    ] = 0.0

    return stressed


# ============================================================
# RUN ONE SCENARIO
# ============================================================

def run_scenario(
    events,
    outcome_lookup,
    predictions,
    scenario_name,
    scenario,
):

    # --------------------------------------------------------
    # Scenario economics
    # --------------------------------------------------------

    action_cost = {
        action:
            cost
            * scenario[
                "action_cost_multiplier"
            ]

        for action, cost
        in BASE_ACTION_COST.items()
    }

    friction_cost = {
        action:
            cost
            * scenario[
                "friction_cost_multiplier"
            ]

        for action, cost
        in BASE_FRICTION_COST.items()
    }

    optimizer = EVOptimizer(
        action_cost=action_cost,
        friction_cost=friction_cost,
    )

    policy_engine = PolicyEngine()

    # --------------------------------------------------------
    # Stress probabilities
    # --------------------------------------------------------

    stressed_predictions = (
        apply_probability_stress(
            predictions,
            scenario,
        )
    )

    # --------------------------------------------------------
    # Event lookup
    # --------------------------------------------------------

    event_lookup = (
        events
        .set_index("customer_id")
    )

    grouped = (
        stressed_predictions
        .groupby(
            "customer_id",
            sort=False
        )
    )

    results = []

    total = len(grouped)

    # ========================================================
    # PROCESS EACH EVENT
    # ========================================================

    for index, (
        customer_id,
        group
    ) in enumerate(
        grouped,
        start=1
    ):

        # ----------------------------------------------------
        # Retrieve original event
        # ----------------------------------------------------

        event = (
            event_lookup
            .loc[customer_id]
            .to_dict()
        )

        # customer_id became the index.
        # Restore it for evaluate_action().
        event["customer_id"] = (
            customer_id
        )

        # ----------------------------------------------------
        # Build probability dictionary
        # ----------------------------------------------------

        probabilities = {}

        for _, row in group.iterrows():

            probabilities[
                row["action"]
            ] = float(
                row["probability"]
            )

        # ----------------------------------------------------
        # POLICY FILTER
        # ----------------------------------------------------

        allowed_actions = (
            policy_engine
            .get_allowed_actions(

                actions=list(
                    probabilities.keys()
                ),

                amount=float(
                    event[
                        "subscription_amount"
                    ]
                ),

                previous_retry_count=int(
                    event.get(
                        "previous_retry_count",
                        0
                    )
                ),

                days_since_failure=int(
                    event.get(
                        "days_since_failure",
                        0
                    )
                ),

                previous_outreach_count=int(
                    event.get(
                        "previous_outreach_count",
                        0
                    )
                ),
            )
        )

        if not allowed_actions:

            allowed_actions = [
                "stop"
            ]

        # ----------------------------------------------------
        # Keep only permitted actions
        # ----------------------------------------------------

        allowed_probabilities = {

            action:
                probabilities.get(
                    action,
                    0.0
                )

            for action
            in allowed_actions
        }

        # ----------------------------------------------------
        # EXPECTED VALUE OPTIMIZATION
        # ----------------------------------------------------

        evaluations = (
            optimizer
            .evaluate_actions(

                amount=float(
                    event[
                        "subscription_amount"
                    ]
                ),

                recovery_probabilities=(
                    allowed_probabilities
                ),
            )
        )

        winner = evaluations[0]

        # ----------------------------------------------------
        # REALIZED SIMULATED OUTCOME
        # ----------------------------------------------------

        realized = evaluate_action(

            event=event,

            action=winner.action,

            outcome_lookup=(
                outcome_lookup
            ),
        )

        # ----------------------------------------------------
        # Net value under stressed economics
        # ----------------------------------------------------

        stressed_net_value = (

            realized[
                "recovered_revenue"
            ]

            - winner.action_cost

            - winner.friction_cost
        )

        # ----------------------------------------------------
        # Store result
        # ----------------------------------------------------

        results.append({

            "customer_id":
                customer_id,

            "action":
                winner.action,

            "recovered":
                realized[
                    "recovered"
                ],

            "recovered_revenue":
                realized[
                    "recovered_revenue"
                ],

            "expected_value":
                winner.expected_value,

            "stressed_net_value":
                stressed_net_value,
        })

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if index % 2000 == 0:

            print(
                f"  Evaluated "
                f"{index:,}/{total:,}"
            )

    return pd.DataFrame(
        results
    )


# ============================================================
# SUMMARIZE
# ============================================================

def summarize(
    results,
    scenario_name,
):

    total_events = len(
        results
    )

    recovered = (
        results[
            "recovered"
        ].sum()
    )

    recovery_rate = (

        recovered
        / total_events

        if total_events
        else 0.0
    )

    recovered_revenue = (
        results[
            "recovered_revenue"
        ].sum()
    )

    net_value = (
        results[
            "stressed_net_value"
        ].sum()
    )

    average_net_value = (

        net_value
        / total_events

        if total_events
        else 0.0
    )

    counts = (
        results[
            "action"
        ]
        .value_counts()
        .to_dict()
    )

    return {

        "scenario":
            scenario_name,

        "recovery_rate":
            recovery_rate,

        "recovered_revenue":
            recovered_revenue,

        "net_value":
            net_value,

        "average_net_value":
            average_net_value,

        "payment_link":
            counts.get(
                "payment_link",
                0
            ),

        "retry_later":
            counts.get(
                "retry_later",
                0
            ),

        "retry_now":
            counts.get(
                "retry_now",
                0
            ),

        "human_escalation":
            counts.get(
                "human_escalation",
                0
            ),

        "stop":
            counts.get(
                "stop",
                0
            ),
    }


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(
    summaries
):

    print()
    print("=" * 125)
    print(
        "ADAPTIVE REVENUE RECOVERY"
    )
    print(
        "ADVANCED MODEL + ECONOMIC ROBUSTNESS TEST"
    )
    print("=" * 125)

    print()

    print(
        f"{'Scenario':<30}"
        f"{'Recovery':>11}"
        f"{'Net Value':>18}"
        f"{'Avg/Event':>14}"
        f"{'Payment':>12}"
        f"{'Retry':>12}"
        f"{'Human':>10}"
    )

    print("-" * 125)

    for summary in summaries:

        print(

            f"{summary['scenario']:<30}"

            f"{summary['recovery_rate']:>10.2%}"

            f"{summary['net_value']:>18,.2f}"

            f"{summary['average_net_value']:>14,.2f}"

            f"{summary['payment_link']:>12,}"

            f"{summary['retry_later']:>12,}"

            f"{summary['human_escalation']:>10,}"
        )

    print("=" * 125)


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 80)
    print(
        "ADAPTIVE REVENUE RECOVERY"
    )
    print(
        "ADVANCED ROBUSTNESS / STRESS TEST"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print()
    print(
        "Loading experiment data..."
    )

    events, outcomes = load_data()

    print(
        f"Events loaded: "
        f"{len(events):,}"
    )

    print(
        f"Outcome rows loaded: "
        f"{len(outcomes):,}"
    )

    # --------------------------------------------------------
    # OUTCOME LOOKUP
    # --------------------------------------------------------

    outcome_lookup = (
        create_outcome_lookup(
            outcomes
        )
    )

    # --------------------------------------------------------
    # LOAD TRAINED MODEL
    # --------------------------------------------------------

    print()
    print(
        "Loading trained recovery model..."
    )

    predictor = RecoveryPredictor()

    # --------------------------------------------------------
    # BATCH PREDICTION
    # --------------------------------------------------------

    predictions = batch_predict(
        events,
        predictor
    )

    print(
        "  Batch prediction complete."
    )

    # --------------------------------------------------------
    # RUN SCENARIOS
    # --------------------------------------------------------

    summaries = []

    for (
        scenario_name,
        scenario
    ) in SCENARIOS.items():

        print()
        print(
            f"Running scenario: "
            f"{scenario_name}"
        )

        results = run_scenario(

            events=events,

            outcome_lookup=(
                outcome_lookup
            ),

            predictions=(
                predictions
            ),

            scenario_name=(
                scenario_name
            ),

            scenario=(
                scenario
            ),
        )

        summary = summarize(
            results,
            scenario_name
        )

        summaries.append(
            summary
        )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print_results(
        summaries
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    output = pd.DataFrame(
        summaries
    )

    output_path = (
        "data/advanced_robustness_results.csv"
    )

    output.to_csv(
        output_path,
        index=False
    )

    print()
    print(
        "Results saved to:"
    )

    print(
        output_path
    )

    print()
    print(
        "ADVANCED ROBUSTNESS TEST COMPLETE"
    )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()