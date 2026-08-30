from dataclasses import dataclass
from typing import Dict, Any, List

from src.decision.ev_optimizer import EVOptimizer
from src.decision.policy_engine import PolicyEngine
from src.models.predictor import RecoveryPredictor


# ============================================================
# AGENT DECISION
# ============================================================

@dataclass
class AgentDecision:

    customer_id: int

    amount: float

    selected_action: str

    recovery_probability: float

    expected_revenue: float

    action_cost: float

    friction_cost: float

    expected_value: float

    policy_reason: str

    alternative_actions: List[Dict[str, Any]]


# ============================================================
# RECOVERY AGENT
# ============================================================

class RecoveryAgent:
    """
    Adaptive Revenue Recovery Agent.

    Responsibilities:

    1. Receive a revenue-at-risk event.
    2. Use the trained ML model to predict recovery
       probability for every possible action.
    3. Apply deterministic policy constraints.
    4. Calculate expected value for permitted actions.
    5. Select the best permitted action.
    6. Produce an auditable decision.

    The agent can either:
        - generate probabilities itself using the predictor, OR
        - accept precomputed probabilities from the API.
    """

    def __init__(
        self,
        optimizer: EVOptimizer | None = None,
        policy_engine: PolicyEngine | None = None,
        predictor: RecoveryPredictor | None = None,
    ):

        self.optimizer = (
            optimizer
            if optimizer is not None
            else EVOptimizer()
        )

        self.policy_engine = (
            policy_engine
            if policy_engine is not None
            else PolicyEngine()
        )

        self.predictor = (
            predictor
            if predictor is not None
            else RecoveryPredictor()
        )

    # ========================================================
    # PREDICT RECOVERY
    # ========================================================

    def predict_recovery(
        self,
        event: Dict[str, Any],
    ) -> Dict[str, float]:
        """
        Use the trained ML model to predict the probability
        of recovery for every possible action.
        """

        return self.predictor.predict_all(event)

    # ========================================================
    # BATCH DECISIONS
    # ========================================================

    def decide_batch(
        self,
        events: List[Dict[str, Any]],
    ) -> List[AgentDecision]:
        """
        Make decisions for many events efficiently.

        ML predictions are generated in one batch.
        Policy and EV decisions are then applied
        independently to each event.
        """

        if not events:
            return []

        # ----------------------------------------------------
        # STEP 1 — Batch ML prediction
        # ----------------------------------------------------

        all_probabilities = (
            self.predictor.predict_all_batch(
                events
            )
        )

        decisions = []

        # ----------------------------------------------------
        # STEP 2 — Process each event
        # ----------------------------------------------------

        for event, recovery_probabilities in zip(
            events,
            all_probabilities
        ):

            amount = float(
                event["subscription_amount"]
            )

            customer_id = int(
                event["customer_id"]
            )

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

            previous_outreach_count = int(
                event.get(
                    "previous_outreach_count",
                    0
                )
            )


            # ------------------------------------------------
            # Policy filtering
            # ------------------------------------------------

            candidate_actions = list(
                recovery_probabilities.keys()
            )

            allowed_actions = (
                self.policy_engine
                .get_allowed_actions(
                    actions=candidate_actions,
                    amount=amount,
                    previous_retry_count=previous_retry_count,
                    days_since_failure=days_since_failure,
                    previous_outreach_count=previous_outreach_count,
                )
            )

            # ------------------------------------------------
            # Safety fallback
            # ------------------------------------------------

            if not allowed_actions:
                allowed_actions = ["stop"]

            # ------------------------------------------------
            # Only evaluate permitted actions
            # ------------------------------------------------

            allowed_probabilities = {
                action:
                    recovery_probabilities.get(
                        action,
                        0.0
                    )
                for action in allowed_actions
            }

            # ------------------------------------------------
            # EV optimization
            # ------------------------------------------------

            evaluations = (
                self.optimizer
                .evaluate_actions(
                    amount=amount,
                    recovery_probabilities=(
                        allowed_probabilities
                    ),
                )
            )

            winner = evaluations[0]

            # ------------------------------------------------
            # Final policy verification
            # ------------------------------------------------

            policy_result = (
                self.policy_engine
                .check_action(
                    action=winner.action,
                    amount=amount,
                    previous_retry_count=previous_retry_count,
                    days_since_failure=days_since_failure,
                    previous_outreach_count=previous_outreach_count,
                )
            )

            # ------------------------------------------------
            # Alternatives
            # ------------------------------------------------

            alternatives = []

            for evaluation in evaluations:

                if evaluation.action == winner.action:
                    continue

                alternatives.append({

                    "action":
                        evaluation.action,

                    "recovery_probability":
                        evaluation.recovery_probability,

                    "expected_value":
                        evaluation.expected_value,
                })

            # ------------------------------------------------
            # Store decision
            # ------------------------------------------------

            decisions.append(
                AgentDecision(

                    customer_id=customer_id,

                    amount=amount,

                    selected_action=winner.action,

                    recovery_probability=(
                        winner.recovery_probability
                    ),

                    expected_revenue=(
                        winner.expected_revenue
                    ),

                    action_cost=(
                        winner.action_cost
                    ),

                    friction_cost=(
                        winner.friction_cost
                    ),

                    expected_value=(
                        winner.expected_value
                    ),

                    policy_reason=(
                        policy_result.reason
                    ),

                    alternative_actions=(
                        alternatives
                    ),
                )
            )

        return decisions

    # ========================================================
    # MAIN DECISION FUNCTION
    # ========================================================

    def decide(
        self,
        event: Dict[str, Any],
        recovery_probabilities: Dict[str, float] | None = None,
    ) -> AgentDecision:

        # ----------------------------------------------------
        # STEP 1 — Get ML predictions
        # ----------------------------------------------------
        #
        # If the API already calculated probabilities,
        # use those.
        #
        # Otherwise, ask the trained model to calculate them.
        #

        if recovery_probabilities is None:

            recovery_probabilities = (
                self.predict_recovery(
                    event
                )
            )

        # ----------------------------------------------------
        # STEP 2 — Extract event information
        # ----------------------------------------------------

        amount = float(
            event["subscription_amount"]
        )

        customer_id = int(
            event["customer_id"]
        )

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

        previous_outreach_count = int(
            event.get(
                "previous_outreach_count",
                0
            )
        )

        # ----------------------------------------------------
        # STEP 3 — Determine candidate actions
        # ----------------------------------------------------

        candidate_actions = list(
            recovery_probabilities.keys()
        )

        # ----------------------------------------------------
        # STEP 4 — Apply policy constraints FIRST
        # ----------------------------------------------------

        allowed_actions = (
            self.policy_engine
            .get_allowed_actions(
                actions=candidate_actions,
                amount=amount,
                previous_retry_count=previous_retry_count,
                days_since_failure=days_since_failure,
                previous_outreach_count=previous_outreach_count,
            )
        )

        # ----------------------------------------------------
        # STEP 5 — Safety fallback
        # ----------------------------------------------------

        if not allowed_actions:
            allowed_actions = ["stop"]

        # ----------------------------------------------------
        # STEP 6 — Keep only permitted probabilities
        # ----------------------------------------------------

        allowed_probabilities = {

            action:
                recovery_probabilities.get(
                    action,
                    0.0
                )

            for action in allowed_actions
        }

        # ----------------------------------------------------
        # STEP 7 — Calculate expected value
        # ----------------------------------------------------

        evaluations = (
            self.optimizer
            .evaluate_actions(
                amount=amount,
                recovery_probabilities=(
                    allowed_probabilities
                ),
            )
        )

        # ----------------------------------------------------
        # STEP 8 — Select best permitted action
        # ----------------------------------------------------

        winner = evaluations[0]

        # ----------------------------------------------------
        # STEP 9 — Verify policy one final time
        # ----------------------------------------------------

        policy_result = (
            self.policy_engine
            .check_action(
                action=winner.action,
                amount=amount,
                previous_retry_count=previous_retry_count,
                days_since_failure=days_since_failure,
                previous_outreach_count=previous_outreach_count,
            )
        )

        # ----------------------------------------------------
        # STEP 10 — Store alternatives
        # ----------------------------------------------------

        alternatives = []

        for evaluation in evaluations:

            if evaluation.action == winner.action:
                continue

            alternatives.append({

                "action":
                    evaluation.action,

                "recovery_probability":
                    evaluation.recovery_probability,

                "expected_value":
                    evaluation.expected_value,

            })

        # ----------------------------------------------------
        # STEP 11 — Return auditable decision
        # ----------------------------------------------------

        return AgentDecision(

            customer_id=customer_id,

            amount=amount,

            selected_action=winner.action,

            recovery_probability=(
                winner.recovery_probability
            ),

            expected_revenue=(
                winner.expected_revenue
            ),

            action_cost=(
                winner.action_cost
            ),

            friction_cost=(
                winner.friction_cost
            ),

            expected_value=(
                winner.expected_value
            ),

            policy_reason=(
                policy_result.reason
            ),

            alternative_actions=alternatives,
        )


# ============================================================
# HUMAN-READABLE EXPLANATION
# ============================================================

def explain_decision(
    decision: AgentDecision
) -> str:

    lines = []

    lines.append(
        "=" * 65
    )

    lines.append(
        "ADAPTIVE REVENUE RECOVERY DECISION"
    )

    lines.append(
        "=" * 65
    )

    lines.append(
        f"Customer: {decision.customer_id}"
    )

    lines.append(
        f"Revenue at risk: ₹{decision.amount:,.2f}"
    )

    lines.append("")

    lines.append(
        f"Selected action: "
        f"{decision.selected_action}"
    )

    lines.append(
        f"Recovery probability: "
        f"{decision.recovery_probability:.2%}"
    )

    lines.append(
        f"Expected revenue: "
        f"₹{decision.expected_revenue:,.2f}"
    )

    lines.append(
        f"Action cost: "
        f"₹{decision.action_cost:,.2f}"
    )

    lines.append(
        f"Friction cost: "
        f"₹{decision.friction_cost:,.2f}"
    )

    lines.append(
        f"Expected net value: "
        f"₹{decision.expected_value:,.2f}"
    )

    lines.append("")

    lines.append(
        f"Policy: {decision.policy_reason}"
    )

    lines.append("")

    lines.append(
        "ALTERNATIVES"
    )

    lines.append(
        "-" * 65
    )

    for alternative in decision.alternative_actions:

        lines.append(
            f"{alternative['action']:<20}"
            f"P={alternative['recovery_probability']:.2%}  "
            f"EV=₹{alternative['expected_value']:,.2f}"
        )

    lines.append(
        "=" * 65
    )

    return "\n".join(lines)


# ============================================================
# LOCAL END-TO-END TEST
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Create the complete agent
    # --------------------------------------------------------

    agent = RecoveryAgent()

    # --------------------------------------------------------
    # Example revenue-at-risk event
    # --------------------------------------------------------

    event = {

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

        "previous_outreach_count":
            0,
    }

    # --------------------------------------------------------
    # The agent automatically uses the trained ML model.
    # --------------------------------------------------------

    decision = agent.decide(
        event=event
    )

    # --------------------------------------------------------
    # Display decision
    # --------------------------------------------------------

    print(
        explain_decision(
            decision
        )
    )