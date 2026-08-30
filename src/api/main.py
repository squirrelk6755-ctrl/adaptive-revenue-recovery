from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.recovery_agent import (
    RecoveryAgent,
)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Adaptive Revenue Recovery API",
    description=(
        "AI-powered revenue recovery decision engine."
    ),
    version="1.0.0",
)


# ============================================================
# AGENT
# ============================================================

agent = RecoveryAgent()


# ============================================================
# REQUEST MODEL
# ============================================================

class RecoveryRequest(BaseModel):
    """
    Input received when a payment failure
    needs a recovery decision.
    """

    customer_id: int

    subscription_amount: float = Field(
        gt=0
    )

    tenure_months: int = Field(
        ge=0
    )

    payment_method: str

    historical_success_rate: float = Field(
        ge=0,
        le=1
    )

    historical_failures: int = Field(
        ge=0
    )

    previous_recovery_rate: float = Field(
        ge=0,
        le=1
    )

    engagement_score: float = Field(
        ge=0,
        le=1
    )

    failure_reason: str

    days_since_failure: int = Field(
        ge=0
    )

    previous_retry_count: int = Field(
        ge=0
    )

    previous_outreach_count: int = Field(
        ge=0
    )

    system_status: str = "normal"


# ============================================================
# RESPONSE CONVERSION
# ============================================================

def decision_to_dict(
    decision,
) -> Dict[str, Any]:

    return {

        "customer_id":
            decision.customer_id,

        "amount":
            decision.amount,

        "selected_action":
            decision.selected_action,

        "recovery_probability":
            decision.recovery_probability,

        "expected_revenue":
            decision.expected_revenue,

        "action_cost":
            decision.action_cost,

        "friction_cost":
            decision.friction_cost,

        "expected_value":
            decision.expected_value,

        "policy_reason":
            decision.policy_reason,

        "alternative_actions":
            decision.alternative_actions,
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def root():

    return {

        "service":
            "Adaptive Revenue Recovery API",

        "status":
            "running",

        "version":
            "1.0.0",
    }


@app.get("/health")
def health():

    return {

        "status":
            "healthy",

        "agent":
            "ready",
    }


# ============================================================
# MAKE RECOVERY DECISION
# ============================================================

@app.post("/api/v1/recovery/decide")
def decide_recovery(
    request: RecoveryRequest,
):

    try:

        event = {

            "customer_id":
                request.customer_id,

            "subscription_amount":
                request.subscription_amount,

            "tenure_months":
                request.tenure_months,

            "payment_method":
                request.payment_method,

            "historical_success_rate":
                request.historical_success_rate,

            "historical_failures":
                request.historical_failures,

            "previous_recovery_rate":
                request.previous_recovery_rate,

            "engagement_score":
                request.engagement_score,

            "failure_reason":
                request.failure_reason,

            "days_since_failure":
                request.days_since_failure,

            "previous_retry_count":
                request.previous_retry_count,

            "previous_outreach_count":
                request.previous_outreach_count,

            "system_status":
                request.system_status,
        }

        # ----------------------------------------------------
        # Get ML recovery probabilities
        # ----------------------------------------------------

        recovery_probabilities = (
            agent.predictor.predict_all(
                event
            )
        )

        # ----------------------------------------------------
        # Make final policy + EV decision
        # ----------------------------------------------------

        decision = agent.decide(
            event=event,
            recovery_probabilities=(
                recovery_probabilities
            ),
        )

        response = decision_to_dict(
            decision
        )

        # ----------------------------------------------------
        # Include all ML probabilities
        # ----------------------------------------------------

        response[
            "recovery_probabilities"
        ] = recovery_probabilities

        return response

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ============================================================
# SIMPLE ACTION PROBABILITY ENDPOINT
# ============================================================

@app.post("/api/v1/recovery/predict")
def predict_recovery(
    request: RecoveryRequest,
):

    try:

        event = {

            "customer_id":
                request.customer_id,

            "subscription_amount":
                request.subscription_amount,

            "tenure_months":
                request.tenure_months,

            "payment_method":
                request.payment_method,

            "historical_success_rate":
                request.historical_success_rate,

            "historical_failures":
                request.historical_failures,

            "previous_recovery_rate":
                request.previous_recovery_rate,

            "engagement_score":
                request.engagement_score,

            "failure_reason":
                request.failure_reason,

            "days_since_failure":
                request.days_since_failure,

            "previous_retry_count":
                request.previous_retry_count,

            "previous_outreach_count":
                request.previous_outreach_count,

            "system_status":
                request.system_status,
        }

        probabilities = (
            agent.predictor.predict_all(
                event
            )
        )

        return {

            "customer_id":
                request.customer_id,

            "recovery_probabilities":
                probabilities,
        }

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ============================================================
# RUN DIRECTLY
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )