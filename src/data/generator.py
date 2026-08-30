import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_SEED = 42
NUM_EVENTS = 12_000

rng = np.random.default_rng(RANDOM_SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. GENERATE CUSTOMER INFORMATION
# ============================================================

def generate_customers(num_events: int) -> pd.DataFrame:

    customer_id = np.arange(
        100000,
        100000 + num_events
    )

    # How long the customer has had the subscription
    tenure_months = np.clip(
        rng.gamma(
            shape=2.5,
            scale=7,
            size=num_events
        ).round().astype(int),
        1,
        60
    )

    # Monthly subscription amount
    subscription_amount = np.round(
        np.exp(
            rng.normal(
                np.log(2500),
                0.9,
                num_events
            )
        ),
        -1
    )

    subscription_amount = np.clip(
        subscription_amount,
        199,
        75000
    )

    # Payment method
    payment_method = rng.choice(
        [
            "upi",
            "card",
            "netbanking",
            "wallet"
        ],
        size=num_events,
        p=[0.48, 0.34, 0.12, 0.06]
    )

    # Historical payment success rate
    historical_success_rate = np.clip(
        0.55
        + 0.35 * rng.beta(7, 2, num_events)
        + 0.05 * np.tanh(
            (tenure_months - 12) / 12
        ),
        0.50,
        0.99
    )

    # Number of historical failures
    historical_failures = rng.poisson(
        np.clip(
            (1 - historical_success_rate) * 8,
            0.1,
            4
        )
    )

    # How often previous failures were eventually recovered
    previous_recovery_rate = np.clip(
        0.15
        + 0.75 * historical_success_rate
        + rng.normal(0, 0.08, num_events),
        0.02,
        0.98
    )

    # Customer engagement
    engagement_score = np.clip(
        0.15
        + 0.55 * previous_recovery_rate
        + 0.15 * rng.beta(4, 2, num_events)
        + 0.05 * np.tanh(
            (tenure_months - 6) / 12
        )
        + rng.normal(0, 0.08, num_events),
        0,
        1
    )

    return pd.DataFrame({
        "customer_id": customer_id,
        "subscription_amount": subscription_amount,
        "tenure_months": tenure_months,
        "payment_method": payment_method,
        "historical_success_rate": historical_success_rate,
        "historical_failures": historical_failures,
        "previous_recovery_rate": previous_recovery_rate,
        "engagement_score": engagement_score
    })


# ============================================================
# 2. GENERATE FAILED PAYMENT EVENTS
# ============================================================

def generate_payment_events(
    customers: pd.DataFrame
) -> pd.DataFrame:

    num_events = len(customers)

    failure_reason = rng.choice(
        [
            "temporary_bank_decline",
            "insufficient_funds",
            "expired_method",
            "authentication_failure",
            "gateway_degradation"
        ],
        size=num_events,
        p=[0.27, 0.28, 0.15, 0.12, 0.18]
    )

    days_since_failure = rng.choice(
        [0, 1, 2, 3, 4, 5],
        size=num_events,
        p=[0.38, 0.24, 0.16, 0.10, 0.07, 0.05]
    )

    previous_retry_count = rng.choice(
        [0, 1, 2],
        size=num_events,
        p=[0.62, 0.27, 0.11]
    )

    # System condition
    system_status = np.where(
        failure_reason == "gateway_degradation",
        rng.choice(
            ["degraded", "severe_outage"],
            size=num_events,
            p=[0.75, 0.25]
        ),
        rng.choice(
            ["normal", "degraded"],
            size=num_events,
            p=[0.90, 0.10]
        )
    )

    events = customers.copy()

    events["failure_reason"] = failure_reason
    events["days_since_failure"] = days_since_failure
    events["previous_retry_count"] = previous_retry_count
    events["system_status"] = system_status

    return events


# ============================================================
# 3. HIDDEN RECOVERY WORLD
# ============================================================

ACTIONS = [
    "retry_now",
    "retry_later",
    "payment_link",
    "human_escalation",
    "stop"
]


ACTION_COST = {
    "retry_now": 2.0,
    "retry_later": 2.0,
    "payment_link": 1.0,
    "human_escalation": 100.0,
    "stop": 0.0
}


FRICTION_COST = {
    "retry_now": 1.0,
    "retry_later": 1.0,
    "payment_link": 3.0,
    "human_escalation": 8.0,
    "stop": 0.0
}


# How different failure reasons affect each action.
REASON_EFFECT = {

    "temporary_bank_decline": {
        "retry_now": -0.20,
        "retry_later": 0.20,
        "payment_link": 0.05,
        "human_escalation": 0.02
    },

    "insufficient_funds": {
        "retry_now": -0.10,
        "retry_later": 0.10,
        "payment_link": 0.18,
        "human_escalation": 0.03
    },

    "expired_method": {
        "retry_now": -0.30,
        "retry_later": -0.20,
        "payment_link": 0.28,
        "human_escalation": 0.08
    },

    "authentication_failure": {
        "retry_now": -0.08,
        "retry_later": 0.02,
        "payment_link": 0.14,
        "human_escalation": 0.12
    },

    "gateway_degradation": {
        "retry_now": -0.30,
        "retry_later": 0.22,
        "payment_link": 0.00,
        "human_escalation": 0.04
    }
}


# ============================================================
# 4. GENERATE ACTION OUTCOMES
# ============================================================

def generate_action_outcomes(
    events: pd.DataFrame
) -> pd.DataFrame:

    outcome_rows = []

    base_probability = (
        0.08
        + 0.45 * events["historical_success_rate"].values
        + 0.22 * events["previous_recovery_rate"].values
        + 0.12 * events["engagement_score"].values
        + 0.03 * np.tanh(
            (events["tenure_months"].values - 12) / 12
        )
    )

    for action in ACTIONS:

        probability = base_probability.copy()

        # Stop means we don't attempt recovery.
        if action == "stop":

            probability = np.zeros(len(events))

        else:

            # Failure reason effect
            probability += np.array([
                REASON_EFFECT[
                    reason
                ][action]
                for reason in events["failure_reason"]
            ])

            # Effect of previous retry attempts
            if action == "retry_now":

                probability += (
                    -0.04
                    * events["previous_retry_count"].values
                )

            elif action == "retry_later":

                probability += (
                    -0.01
                    * events["previous_retry_count"].values
                )

            elif action == "payment_link":

                probability += (
                    0.02
                    * (
                        events["engagement_score"].values
                        > 0.55
                    )
                )

            elif action == "human_escalation":

                probability += (
                    0.08
                    * (
                        events["subscription_amount"].values
                        > 15000
                    )
                )

            # System degradation
            if action == "retry_now":

                probability += np.where(
                    events["system_status"].values
                    == "degraded",
                    -0.20,
                    0
                )

            elif action == "retry_later":

                probability += np.where(
                    events["system_status"].values
                    == "severe_outage",
                    -0.08,
                    0
                )

            # Human escalation becomes more valuable
            # for high-value payments.
            if action == "human_escalation":

                probability += (
                    0.10
                    * np.clip(
                        np.log1p(
                            events["subscription_amount"].values
                            / 5000
                        ),
                        0,
                        2
                    )
                )

        probability = np.clip(
            probability,
            0.01,
            0.97
        )

        recovered = rng.binomial(
            1,
            probability
        )

        outcome_rows.append(
            pd.DataFrame({
                "customer_id":
                    events["customer_id"],

                "action":
                    action,

                # IMPORTANT:
                # This column represents hidden reality.
                # Our ML model will NEVER use it.
                "recovery_probability_hidden":
                    probability,

                "recovered":
                    recovered,

                "action_cost":
                    ACTION_COST[action],

                "friction_cost":
                    FRICTION_COST[action]
            })
        )

    return pd.concat(
        outcome_rows,
        ignore_index=True
    )


# ============================================================
# 5. MAIN GENERATOR
# ============================================================

def main():

    print("Generating synthetic revenue-recovery environment...")

    customers = generate_customers(
        NUM_EVENTS
    )

    events = generate_payment_events(
        customers
    )

    outcomes = generate_action_outcomes(
        events
    )

    # Save decision-time event data
    events_path = (
        DATA_DIR /
        "revenue_events.csv"
    )

    # Save simulated action outcomes
    outcomes_path = (
        DATA_DIR /
        "action_outcomes.csv"
    )

    events.to_csv(
        events_path,
        index=False
    )

    outcomes.to_csv(
        outcomes_path,
        index=False
    )

    print()
    print("Generation complete!")
    print()
    print(f"Revenue events: {len(events):,}")
    print(f"Action outcomes: {len(outcomes):,}")
    print(
        f"Total revenue at risk: "
        f"₹{events['subscription_amount'].sum():,.0f}"
    )
    print()
    print("Files created:")
    print(events_path)
    print(outcomes_path)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()