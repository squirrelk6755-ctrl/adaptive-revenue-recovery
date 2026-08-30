Adaptive Revenue Recovery

An AI-powered payment recovery decision engine that helps merchants decide what to do after a payment fails.

The system evaluates customer and payment context, predicts recovery probability for multiple interventions, applies policy constraints, and selects the action with the highest expected business value.

Core workflow

Failed payment
      |
      v
Customer + payment context
      |
      v
ML recovery prediction
      |
      v
Policy filtering
      |
      v
Expected-value optimization
      |
      v
Recommended recovery action
      |
      v
Merchant action + confirmation

What the system considers

For each failed payment, the engine can use:

payment amount

payment method

customer tenure

historical success rate

historical failures

previous recovery rate

engagement score

days since failure

previous retry count

previous outreach count

failure reason

system status

Supported recovery actions include:

payment_link

retry_later

retry_now

human_escalation

stop

The final decision is not based on probability alone. Policy rules remove actions that are not allowed, and the economic optimizer compares expected revenue against action cost and customer-friction cost.

Architecture

Streamlit Frontend
 Home / Payments / Insights / Payment Details
                |
                | HTTP JSON
                v
FastAPI API
 /health
 /api/v1/recovery/decide
                |
                v
RecoveryAgent
     |          |           |
     v          v           v
 ML Predictor  Policy     EV Optimizer
               Engine
                |
                v
        Recommended action

Project structure

adaptive-revenue-recovery/
|
├── dashboard/
│   └── app.py
|
├── data/
│   ├── revenue_events.csv
│   ├── action_outcomes.csv
│   ├── experiment_results.csv
│   ├── robustness_results.csv
│   └── advanced_robustness_results.csv
|
├── models/
│   ├── recovery_probability_model.joblib
│   └── model_metrics.csv
|
├── src/
│   ├── agent/
│   │   └── recovery_agent.py
│   ├── api/
│   │   └── main.py
│   ├── data/
│   │   └── generator.py
│   ├── decision/
│   │   ├── ev_optimizer.py
│   │   └── policy_engine.py
│   ├── models/
│   │   ├── predictor.py
│   │   └── train.py
│   └── simulation/
│       ├── experiment.py
│       └── stress_test.py
|
├── requirements.txt
├── README.md
└── .gitignore

Requirements

Python 3.10+

FastAPI

Uvicorn

Streamlit

Pandas

scikit-learn

Requests

Joblib

Setup

From the project root:

python -m venv .venv
.\.venv\Scriptsctivate
pip install -r requirements.txt

Run the backend

python -m uvicorn src.api.main:app --reload

Backend:

http://127.0.0.1:8000

Health check:

http://127.0.0.1:8000/health

Interactive API documentation:

http://127.0.0.1:8000/docs

Run the frontend

Open a second terminal, activate the virtual environment, and run:

streamlit run dashboard/app.py

API

Health

GET /health

Decide recovery

POST /api/v1/recovery/decide
Content-Type: application/json

Example request:

{
  "customer_id": 100001,
  "subscription_amount": 11360,
  "tenure_months": 24,
  "payment_method": "card",
  "historical_success_rate": 0.8504333868179922,
  "historical_failures": 0,
  "previous_recovery_rate": 0.8955679971459726,
  "engagement_score": 0.8481735519689675,
  "failure_reason": "authentication_failure",
  "days_since_failure": 0,
  "previous_retry_count": 1,
  "previous_outreach_count": 0,
  "system_status": "normal"
}

The response contains values such as:

{
  "customer_id": 100001,
  "amount": 11360,
  "selected_action": "payment_link",
  "recovery_probability": 0.9021820080961868,
  "expected_revenue": 10248.787611972682,
  "action_cost": 1,
  "friction_cost": 3,
  "expected_value": 10244.787611972682,
  "policy_reason": "Action satisfies all current policies."
}

Dashboard flow

Open Home to see business KPIs and payment activity.

Open Payments to review failed payment events.

Open a payment to view customer and payment context.

Click Get Recovery Recommendation.

Inspect the exact API request JSON when needed.

Review the recommended action, recovery probability, expected revenue and expected net value.

Execute the recommended recovery action.

Return to Home to see the latest recovery activity.

Open Insights for experiment and robustness results.

Evaluation

The repository contains payment events, action outcomes, experiment results and robustness/stress-test results.

The baseline strategy is a fixed recovery strategy that does not use ML predictions. The adaptive strategy combines ML prediction, policy filtering and economic optimization before selecting an action.

Dashboard experiment metrics are derived from experiment_results.csv when the expected columns are available.

Prototype execution layer

The dashboard action buttons currently represent the merchant action layer of the prototype.

payment_link       -> Send Payment Link
retry_later        -> Schedule Retry
retry_now          -> Retry Payment
human_escalation   -> Assign to Support
stop               -> Close Recovery

A production deployment would connect these actions to the merchant's actual payment provider and operational systems.

Security

Do not commit API keys, passwords, .env files, virtual environments, or other secrets.

The repository .gitignore excludes common local files including:

.venv/
venv/
__pycache__/
*.pyc
.env
.env.*
.vscode/
.idea/

Product idea

Do not treat every failed payment the same way.

Predict the likely recovery outcome, respect business policy, quantify economic value, and choose the next best action.
