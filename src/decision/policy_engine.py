from dataclasses import dataclass
from typing import Dict, List


# ============================================================
# POLICY CONFIGURATION
# ============================================================

MAX_RETRIES = 3
MAX_CUSTOMER_OUTREACH = 2

HUMAN_ESCALATION_THRESHOLD = 50_000

MAX_RECOVERY_WINDOW_DAYS = 7


# ============================================================
# POLICY DECISION
# ============================================================

@dataclass
class PolicyResult:
    action: str
    allowed: bool
    reason: str


# ============================================================
# POLICY ENGINE
# ============================================================

class PolicyEngine:
    """
    Deterministic safety and business-policy layer.

    The optimizer chooses what is economically attractive.
    This engine determines what is actually allowed.
    """

    def __init__(
        self,
        max_retries: int = MAX_RETRIES,
        max_customer_outreach: int = MAX_CUSTOMER_OUTREACH,
        human_escalation_threshold: float = HUMAN_ESCALATION_THRESHOLD,
        max_recovery_window_days: int = MAX_RECOVERY_WINDOW_DAYS,
    ):
        self.max_retries = max_retries
        self.max_customer_outreach = max_customer_outreach
        self.human_escalation_threshold = human_escalation_threshold
        self.max_recovery_window_days = max_recovery_window_days

    # --------------------------------------------------------
    # Check whether one action is allowed
    # --------------------------------------------------------

    def check_action(
        self,
        action: str,
        amount: float,
        previous_retry_count: int,
        days_since_failure: int,
        previous_outreach_count: int = 0,
    ) -> PolicyResult:

        # Basic validation
        if amount < 0:
            return PolicyResult(
                action,
                False,
                "Revenue amount cannot be negative."
            )

        if previous_retry_count < 0:
            return PolicyResult(
                action,
                False,
                "Retry count cannot be negative."
            )

        if days_since_failure < 0:
            return PolicyResult(
                action,
                False,
                "Days since failure cannot be negative."
            )

        # ----------------------------------------------------
        # STOP
        # ----------------------------------------------------

        if action == "stop":
            return PolicyResult(
                action,
                True,
                "Stopping recovery is always permitted."
            )

        # ----------------------------------------------------
        # RECOVERY WINDOW
        # ----------------------------------------------------

        if days_since_failure > self.max_recovery_window_days:
            return PolicyResult(
                action,
                False,
                "Recovery window has expired."
            )

        # ----------------------------------------------------
        # RETRY LIMIT
        # ----------------------------------------------------

        if action in {"retry_now", "retry_later"}:

            if previous_retry_count >= self.max_retries:

                return PolicyResult(
                    action,
                    False,
                    f"Maximum retry limit "
                    f"({self.max_retries}) reached."
                )

        # ----------------------------------------------------
        # CUSTOMER OUTREACH LIMIT
        # ----------------------------------------------------

        if action in {
            "payment_link",
            "human_escalation"
        }:

            if previous_outreach_count >= self.max_customer_outreach:

                return PolicyResult(
                    action,
                    False,
                    "Maximum customer outreach limit reached."
                )

        # ----------------------------------------------------
        # HUMAN ESCALATION POLICY
        # ----------------------------------------------------

        if action == "human_escalation":

            if amount < self.human_escalation_threshold:

                return PolicyResult(
                    action,
                    False,
                    "Amount is below the human escalation threshold."
                )

        # ----------------------------------------------------
        # OTHERWISE ALLOWED
        # ----------------------------------------------------

        return PolicyResult(
            action,
            True,
            "Action satisfies all current policies."
        )

    # --------------------------------------------------------
    # Filter a list of candidate actions
    # --------------------------------------------------------

    def get_allowed_actions(
        self,
        actions: List[str],
        amount: float,
        previous_retry_count: int,
        days_since_failure: int,
        previous_outreach_count: int = 0,
    ) -> List[str]:

        allowed_actions = []

        for action in actions:

            result = self.check_action(
                action=action,
                amount=amount,
                previous_retry_count=previous_retry_count,
                days_since_failure=days_since_failure,
                previous_outreach_count=previous_outreach_count,
            )

            if result.allowed:
                allowed_actions.append(action)

        return allowed_actions

    # --------------------------------------------------------
    # Explain all policy decisions
    # --------------------------------------------------------

    def explain_actions(
        self,
        actions: List[str],
        amount: float,
        previous_retry_count: int,
        days_since_failure: int,
        previous_outreach_count: int = 0,
    ) -> Dict[str, str]:

        explanations = {}

        for action in actions:

            result = self.check_action(
                action=action,
                amount=amount,
                previous_retry_count=previous_retry_count,
                days_since_failure=days_since_failure,
                previous_outreach_count=previous_outreach_count,
            )

            status = "ALLOWED" if result.allowed else "BLOCKED"

            explanations[action] = (
                f"{status}: {result.reason}"
            )

        return explanations


# ============================================================
# LOCAL TEST
# ============================================================

if __name__ == "__main__":

    policy = PolicyEngine()

    actions = [
        "retry_now",
        "retry_later",
        "payment_link",
        "human_escalation",
        "stop",
    ]

    print("POLICY TEST")
    print("=" * 60)

    explanations = policy.explain_actions(
        actions=actions,
        amount=60_000,
        previous_retry_count=1,
        days_since_failure=2,
        previous_outreach_count=0,
    )

    for action, explanation in explanations.items():
        print(
            f"{action:<20} {explanation}"
        )

    print()
    print("Allowed actions:")

    allowed = policy.get_allowed_actions(
        actions=actions,
        amount=60_000,
        previous_retry_count=1,
        days_since_failure=2,
        previous_outreach_count=0,
    )

    for action in allowed:
        print(f"  ✓ {action}")