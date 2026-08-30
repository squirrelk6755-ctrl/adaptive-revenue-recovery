import pandas as pd

from pathlib import Path

from src.agent.recovery_agent import RecoveryAgent
from src.decision.ev_optimizer import ACTION_COST, FRICTION_COST


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"

EVENTS_FILE = DATA_DIR / "revenue_events.csv"
OUTCOMES_FILE = DATA_DIR / "action_outcomes.csv"

RESULTS_FILE = DATA_DIR / "experiment_results.csv"

MAX_RETRIES = 3
MAX_RECOVERY_WINDOW_DAYS = 7


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading experiment data...")

    events = pd.read_csv(
        EVENTS_FILE
    )

    outcomes = pd.read_csv(
        OUTCOMES_FILE
    )

    print(
        f"Events loaded: {len(events):,}"
    )

    print(
        f"Outcome rows loaded: {len(outcomes):,}"
    )

    return events, outcomes


# ============================================================
# CREATE OUTCOME LOOKUP
# ============================================================

def create_outcome_lookup(
    outcomes: pd.DataFrame
):
    """
    Creates a fast lookup:

        (customer_id, action) -> recovered

    The simulator already contains the hidden outcome
    for every possible action.

    We use that hidden outcome ONLY after a strategy
    selects an action.

    This simulates what would have actually happened.
    """

    lookup = {}

    for row in outcomes.itertuples(
        index=False
    ):

        key = (
            int(row.customer_id),
            row.action
        )

        lookup[key] = int(
            row.recovered
        )

    return lookup


# ============================================================
# BASELINE STRATEGY
# ============================================================

def baseline_action(
    event: dict
) -> str:
    """
    Conventional fixed recovery strategy.

    Strategy:

    1. If recovery window has expired -> stop.
    2. If retry limit has been reached -> stop.
    3. Otherwise -> retry later.

    This gives us a simple, defensible fixed-policy baseline.

    IMPORTANT:
    The baseline does NOT see ML predictions.
    """

    previous_retry_count = int(
        event.get(
            "previous_retry_count",
            0
        )
    )

    days_since_failure = int(
        event.get(
            "days_since_failure",
            0
        )
    )

    if days_since_failure > MAX_RECOVERY_WINDOW_DAYS:

        return "stop"

    if previous_retry_count >= MAX_RETRIES:

        return "stop"

    return "retry_later"


# ============================================================
# APPLY REALIZED OUTCOME
# ============================================================

def evaluate_action(
    event: dict,
    action: str,
    outcome_lookup: dict
) -> dict:

    customer_id = int(
        event["customer_id"]
    )

    amount = float(
        event["subscription_amount"]
    )

    recovered = outcome_lookup.get(
        (
            customer_id,
            action
        ),
        0
    )

    recovered_revenue = (
        amount
        if recovered == 1
        else 0.0
    )

    action_cost = ACTION_COST.get(
        action,
        0.0
    )

    friction_cost = FRICTION_COST.get(
        action,
        0.0
    )

    net_value = (
        recovered_revenue
        - action_cost
        - friction_cost
    )

    return {

        "customer_id":
            customer_id,

        "amount":
            amount,

        "action":
            action,

        "recovered":
            recovered,

        "recovered_revenue":
            recovered_revenue,

        "action_cost":
            action_cost,

        "friction_cost":
            friction_cost,

        "net_value":
            net_value,
    }


# ============================================================
# AGGREGATE METRICS
# ============================================================

def calculate_metrics(
    results: pd.DataFrame,
    strategy_name: str
) -> dict:

    total_events = len(
        results
    )

    total_revenue_at_risk = (
        results["amount"].sum()
    )

    recovered_revenue = (
        results["recovered_revenue"].sum()
    )

    total_action_cost = (
        results["action_cost"].sum()
    )

    total_friction_cost = (
        results["friction_cost"].sum()
    )

    net_value = (
        results["net_value"].sum()
    )

    recovered_events = (
        results["recovered"].sum()
    )

    recovery_rate = (
        recovered_events
        / total_events
        if total_events > 0
        else 0
    )

    revenue_recovery_rate = (
        recovered_revenue
        / total_revenue_at_risk
        if total_revenue_at_risk > 0
        else 0
    )

    average_value_per_event = (
        net_value
        / total_events
        if total_events > 0
        else 0
    )

    return {

        "strategy":
            strategy_name,

        "events":
            total_events,

        "revenue_at_risk":
            total_revenue_at_risk,

        "recovered_events":
            int(recovered_events),

        "recovery_rate":
            recovery_rate,

        "recovered_revenue":
            recovered_revenue,

        "revenue_recovery_rate":
            revenue_recovery_rate,

        "action_cost":
            total_action_cost,

        "friction_cost":
            total_friction_cost,

        "net_value":
            net_value,

        "average_net_value_per_event":
            average_value_per_event,
    }


# ============================================================
# RUN BASELINE
# ============================================================

def run_baseline(
    events: pd.DataFrame,
    outcome_lookup: dict
) -> pd.DataFrame:

    print()
    print(
        "Running fixed-policy baseline..."
    )

    results = []

    for row in events.to_dict(
        orient="records"
    ):

        action = baseline_action(
            row
        )

        result = evaluate_action(
            event=row,
            action=action,
            outcome_lookup=outcome_lookup
        )

        results.append(result)

    return pd.DataFrame(
        results
    )


# ============================================================
# RUN ADAPTIVE AGENT
# ============================================================

# ============================================================
# RUN ADAPTIVE AGENT
# ============================================================

def run_agent(
    events: pd.DataFrame,
    outcome_lookup: dict
) -> pd.DataFrame:

    print()
    print(
        "Running adaptive recovery agent..."
    )

    agent = RecoveryAgent()

    event_records = events.to_dict(
        orient="records"
    )

    total_events = len(
        event_records
    )

    print(
        f"  Batch predicting "
        f"{total_events:,} events..."
    )

    # --------------------------------------------------------
    # BATCH AGENT DECISIONS
    # --------------------------------------------------------

    decisions = agent.decide_batch(
        event_records
    )

    print(
        "  Batch prediction complete."
    )

    # --------------------------------------------------------
    # EVALUATE REALIZED OUTCOMES
    # --------------------------------------------------------

    results = []

    for index, (row, decision) in enumerate(
        zip(
            event_records,
            decisions
        ),
        start=1
    ):

        result = evaluate_action(
            event=row,
            action=decision.selected_action,
            outcome_lookup=outcome_lookup
        )

        # ----------------------------------------------------
        # Store agent prediction information
        # ----------------------------------------------------

        result["expected_value"] = (
            decision.expected_value
        )

        result["predicted_recovery_probability"] = (
            decision.recovery_probability
        )

        result["selected_action"] = (
            decision.selected_action
        )

        # ----------------------------------------------------
        # Store second-best alternative
        # ----------------------------------------------------

        if decision.alternative_actions:

            second_best = max(
                decision.alternative_actions,
                key=lambda x: x["expected_value"]
            )

            result["second_best_action"] = (
                second_best["action"]
            )

            result["second_best_probability"] = (
                second_best["recovery_probability"]
            )

            result["second_best_expected_value"] = (
                second_best["expected_value"]
            )

            result["decision_margin"] = (
                decision.expected_value
                - second_best["expected_value"]
            )

        else:

            result["second_best_action"] = (
                "none"
            )

            result["second_best_probability"] = (
                0.0
            )

            result["second_best_expected_value"] = (
                0.0
            )

            result["decision_margin"] = (
                decision.expected_value
            )

        # ----------------------------------------------------
        # Add result
        # ----------------------------------------------------

        results.append(
            result
        )

        # ----------------------------------------------------
        # Progress indicator
        # ----------------------------------------------------

        if index % 2_000 == 0:

            print(
                f"  Evaluated "
                f"{index:,}/{total_events:,}"
            )

    return pd.DataFrame(
        results
    )

# ============================================================
# PRINT COMPARISON
# ============================================================

def print_comparison(
    baseline_metrics: dict,
    agent_metrics: dict
):

    print()
    print("=" * 75)
    print("BASELINE VS ADAPTIVE AGENT")
    print("=" * 75)

    print(
        f"{'Metric':<35}"
        f"{'Baseline':>18}"
        f"{'Adaptive Agent':>20}"
    )

    print("-" * 75)

    metrics = [

        (
            "Recovery rate",
            "recovery_rate",
            "percent"
        ),

        (
            "Revenue recovery rate",
            "revenue_recovery_rate",
            "percent"
        ),

        (
            "Recovered revenue",
            "recovered_revenue",
            "money"
        ),

        (
            "Action cost",
            "action_cost",
            "money"
        ),

        (
            "Friction cost",
            "friction_cost",
            "money"
        ),

        (
            "Net value",
            "net_value",
            "money"
        ),

        (
            "Average net value / event",
            "average_net_value_per_event",
            "money"
        ),
    ]

    for label, key, value_type in metrics:

        baseline_value = (
            baseline_metrics[key]
        )

        agent_value = (
            agent_metrics[key]
        )

        if value_type == "percent":

            baseline_display = (
                f"{baseline_value:.2%}"
            )

            agent_display = (
                f"{agent_value:.2%}"
            )

        else:

            baseline_display = (
                f"₹{baseline_value:,.2f}"
            )

            agent_display = (
                f"₹{agent_value:,.2f}"
            )

        print(
            f"{label:<35}"
            f"{baseline_display:>18}"
            f"{agent_display:>20}"
        )

    print("=" * 75)

    # --------------------------------------------------------
    # Net value improvement
    # --------------------------------------------------------

    baseline_net = (
        baseline_metrics["net_value"]
    )

    agent_net = (
        agent_metrics["net_value"]
    )

    if baseline_net != 0:

        improvement = (
            (agent_net - baseline_net)
            / abs(baseline_net)
        )

    else:

        improvement = 0

    print()

    print(
        f"Net value improvement: "
        f"{improvement:+.2%}"
    )

    print()


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print()
    print("=" * 75)
    print("ADAPTIVE REVENUE RECOVERY EXPERIMENT")
    print("=" * 75)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    events, outcomes = load_data()

    # --------------------------------------------------------
    # Outcome lookup
    # --------------------------------------------------------

    outcome_lookup = (
        create_outcome_lookup(
            outcomes
        )
    )

    # --------------------------------------------------------
    # Baseline
    # --------------------------------------------------------

    baseline_results = run_baseline(
        events,
        outcome_lookup
    )

    # --------------------------------------------------------
    # Adaptive agent
    # --------------------------------------------------------

    agent_results = run_agent(
        events,
        outcome_lookup
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    baseline_metrics = calculate_metrics(
        baseline_results,
        "Fixed Baseline"
    )

    agent_metrics = calculate_metrics(
        agent_results,
        "Adaptive Agent"
    )

    # --------------------------------------------------------
    # Comparison
    # --------------------------------------------------------

    print_comparison(
        baseline_metrics,
        agent_metrics
    )

    # --------------------------------------------------------
    # Save detailed results
    # --------------------------------------------------------

    baseline_results[
        "strategy"
    ] = "baseline"

    agent_results[
        "strategy"
    ] = "adaptive_agent"

    combined_results = pd.concat(
        [
            baseline_results,
            agent_results
        ],
        ignore_index=True
    )

    combined_results.to_csv(
        RESULTS_FILE,
        index=False
    )

    print(
        f"Detailed experiment results saved to:"
    )

    print(
        RESULTS_FILE
    )

    print()
    print(
        "EXPERIMENT COMPLETE"
    )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()