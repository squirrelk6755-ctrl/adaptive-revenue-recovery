from dataclasses import dataclass
from typing import Dict, List


# ============================================================
# ACTION ECONOMICS
# ============================================================

ACTION_COST = {
    "retry_now": 2.0,
    "retry_later": 2.0,
    "payment_link": 1.0,
    "human_escalation": 100.0,
    "stop": 0.0,
}


FRICTION_COST = {
    "retry_now": 1.0,
    "retry_later": 1.0,
    "payment_link": 3.0,
    "human_escalation": 8.0,
    "stop": 0.0,
}


ALL_ACTIONS = [
    "retry_now",
    "retry_later",
    "payment_link",
    "human_escalation",
    "stop",
]


# ============================================================
# DECISION RESULT
# ============================================================

@dataclass
class ActionEvaluation:
    action: str
    recovery_probability: float
    expected_revenue: float
    action_cost: float
    friction_cost: float
    expected_value: float


# ============================================================
# EXPECTED VALUE OPTIMIZER
# ============================================================

class EVOptimizer:
    """
    Converts recovery probabilities into economic decisions.

    The ML model answers:

        "How likely is recovery for this action?"

    This optimizer answers:

        "Which action creates the highest expected net value?"

    IMPORTANT:
    The Policy Engine decides which actions are allowed.
    This optimizer only evaluates the actions it receives.
    It must NEVER re-introduce blocked actions.
    """

    def __init__(
        self,
        action_cost: Dict[str, float] | None = None,
        friction_cost: Dict[str, float] | None = None,
    ):

        self.action_cost = (
            action_cost
            if action_cost is not None
            else ACTION_COST
        )

        self.friction_cost = (
            friction_cost
            if friction_cost is not None
            else FRICTION_COST
        )

    # ========================================================
    # CALCULATE EV FOR ONE ACTION
    # ========================================================

    def calculate_ev(
        self,
        amount: float,
        recovery_probability: float,
        action: str,
    ) -> ActionEvaluation:

        if action not in ALL_ACTIONS:
            raise ValueError(
                f"Unknown action: {action}"
            )

        if amount < 0:
            raise ValueError(
                "Amount cannot be negative."
            )

        if not 0 <= recovery_probability <= 1:
            raise ValueError(
                "Recovery probability must be between 0 and 1."
            )

        expected_revenue = (
            amount * recovery_probability
        )

        action_cost = self.action_cost[action]

        friction_cost = self.friction_cost[action]

        expected_value = (
            expected_revenue
            - action_cost
            - friction_cost
        )

        return ActionEvaluation(
            action=action,
            recovery_probability=recovery_probability,
            expected_revenue=expected_revenue,
            action_cost=action_cost,
            friction_cost=friction_cost,
            expected_value=expected_value,
        )

    # ========================================================
    # EVALUATE CANDIDATE ACTIONS
    # ========================================================

    def evaluate_actions(
        self,
        amount: float,
        recovery_probabilities: Dict[str, float],
    ) -> List[ActionEvaluation]:

        # The Policy Engine controls the candidate actions.
        # Therefore, we ONLY evaluate actions explicitly
        # supplied by the caller.

        if not recovery_probabilities:
            raise ValueError(
                "No candidate actions were provided."
            )

        evaluations = []

        for action, probability in (
            recovery_probabilities.items()
        ):

            evaluation = self.calculate_ev(
                amount=amount,
                recovery_probability=probability,
                action=action,
            )

            evaluations.append(
                evaluation
            )

        return sorted(
            evaluations,
            key=lambda x: x.expected_value,
            reverse=True,
        )

    # ========================================================
    # SELECT HIGHEST-VALUE ACTION
    # ========================================================

    def choose_action(
        self,
        amount: float,
        recovery_probabilities: Dict[str, float],
    ) -> ActionEvaluation:

        evaluations = self.evaluate_actions(
            amount,
            recovery_probabilities,
        )

        return evaluations[0]

    # ========================================================
    # HUMAN-READABLE EXPLANATION
    # ========================================================

    def explain_decision(
        self,
        amount: float,
        recovery_probabilities: Dict[str, float],
    ) -> str:

        evaluations = self.evaluate_actions(
            amount,
            recovery_probabilities,
        )

        winner = evaluations[0]

        lines = []

        lines.append(
            f"Revenue at risk: ₹{amount:,.2f}"
        )

        lines.append("")

        lines.append(
            "ACTION COMPARISON"
        )

        lines.append(
            "-" * 60
        )

        for result in evaluations:

            lines.append(
                f"{result.action:<20}"
                f"P={result.recovery_probability:.2%}  "
                f"EV=₹{result.expected_value:,.2f}"
            )

        lines.append("")

        lines.append(
            f"SELECTED ACTION: "
            f"{winner.action}"
        )

        lines.append(
            f"Expected net value: "
            f"₹{winner.expected_value:,.2f}"
        )

        return "\n".join(lines)


# ============================================================
# QUICK LOCAL TEST
# ============================================================

if __name__ == "__main__":

    optimizer = EVOptimizer()

    probabilities = {

        "retry_now": 0.25,

        "retry_later": 0.70,

        "payment_link": 0.45,

        "human_escalation": 0.72,

        "stop": 0.00,
    }

    amount = 10_000

    print(
        optimizer.explain_decision(
            amount,
            probabilities,
        )
    )