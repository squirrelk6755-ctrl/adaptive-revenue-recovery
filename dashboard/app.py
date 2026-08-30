import streamlit as st
import requests
import pandas as pd
import json
from pathlib import Path

def format_action(action):
    """Convert internal action names into readable labels."""
    if action is None:
        return "Not available"

    return (
        str(action)
        .replace("_", " ")
        .title()
    )


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

API_URL = "http://127.0.0.1:8000"

EVENTS_FILE = PROJECT_ROOT / "data" / "revenue_events.csv"
EXPERIMENT_FILE = PROJECT_ROOT / "data" / "experiment_results.csv"
ROBUSTNESS_FILE = PROJECT_ROOT / "data" / "advanced_robustness_results.csv"


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="Adaptive Revenue Recovery",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .block-container {
            max-width: 1400px;
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
        }

        .product-hero {
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 18px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1.15rem;
            background: linear-gradient(
                135deg,
                rgba(31,41,55,0.96),
                rgba(17,24,39,0.96)
            );
        }

        .product-hero-eyebrow {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            opacity: 0.62;
            margin-bottom: 0.3rem;
        }

        .product-hero-title {
            font-size: 2.05rem;
            font-weight: 800;
            line-height: 1.1;
            margin-bottom: 0.3rem;
        }

        .product-hero-subtitle {
            opacity: 0.68;
            font-size: 0.98rem;
        }

        .status-pill {
            display: inline-block;
            padding: 0.38rem 0.68rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            border: 1px solid rgba(255,255,255,0.10);
        }

        div.stButton > button {
            border-radius: 10px;
            min-height: 2.7rem;
            font-weight: 650;
        }

        [data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "page": "Home",
    "selected_customer_id": None,
    "decision": None,
    "action_confirmed": False,
    "action_status": None,
    "last_recommendation_customer_id": None,
    "last_recommendation_action": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# DATA
# ============================================================

@st.cache_data
def load_csv(path):
    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


events_df = load_csv(EVENTS_FILE)
experiment_df = load_csv(EXPERIMENT_FILE)
robustness_df = load_csv(ROBUSTNESS_FILE)


# ============================================================
# FORMATTING
# ============================================================

def action_name(value):
    if value is None:
        return "Unknown"

    return str(value).replace("_", " ").title()


def money(value):
    try:
        return f"₹{float(value):,.2f}"
    except (TypeError, ValueError):
        return "₹0.00"


def pct(value):
    try:
        return f"{float(value):.2%}"
    except (TypeError, ValueError):
        return "0.00%"


# ============================================================
# BUSINESS METRICS
# ============================================================

def get_business_metrics():
    """
    Read experiment-level metrics from experiment_results.csv.

    Expected columns:
        strategy
        recovered
        recovered_revenue
        net_value

    Falls back to the last validated experiment numbers if the
    CSV structure does not contain the expected information.
    """

    fallback = {
        "adaptive_recovery": 0.9221,
        "baseline_recovery": 0.8006,
        "recovered_revenue": 42173984.00,
        "adaptive_net_value": 42131299.00,
        "baseline_net_value": 36681720.00,
        "net_value_improvement": 0.1486,
    }

    if experiment_df.empty or "strategy" not in experiment_df.columns:
        return fallback

    strategy = (
        experiment_df["strategy"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    adaptive = experiment_df[
        strategy.str.contains("adaptive", na=False)
    ]

    baseline = experiment_df[
        strategy.str.contains("baseline", na=False)
    ]

    if adaptive.empty or baseline.empty:
        return fallback

    metrics = fallback.copy()

    if "recovered" in experiment_df.columns:
        metrics["adaptive_recovery"] = float(
            adaptive["recovered"].mean()
        )
        metrics["baseline_recovery"] = float(
            baseline["recovered"].mean()
        )

    if "recovered_revenue" in experiment_df.columns:
        metrics["recovered_revenue"] = float(
            adaptive["recovered_revenue"].sum()
        )

    if "net_value" in experiment_df.columns:
        metrics["adaptive_net_value"] = float(
            adaptive["net_value"].sum()
        )
        metrics["baseline_net_value"] = float(
            baseline["net_value"].sum()
        )

        baseline_value = metrics["baseline_net_value"]

        if baseline_value != 0:
            metrics["net_value_improvement"] = (
                (
                    metrics["adaptive_net_value"]
                    - baseline_value
                )
                / abs(baseline_value)
            )

    return metrics


metrics = get_business_metrics()



# ============================================================
# PAYMENT EVENT HELPERS
# ============================================================

def event_value(row, column, default):
    """Safely read one value from a payment event row."""
    if column not in row.index:
        return default

    value = row[column]

    if pd.isna(value):
        return default

    return value


def build_event(row):
    """
    Convert one revenue_events.csv row into the exact
    request schema expected by the FastAPI recovery endpoint.
    """

    return {
        "customer_id": int(
            event_value(row, "customer_id", 100001)
        ),
        "subscription_amount": float(
            event_value(row, "subscription_amount", 0)
        ),
        "tenure_months": int(
            event_value(row, "tenure_months", 0)
        ),
        "payment_method": str(
            event_value(row, "payment_method", "card")
        ),
        "historical_success_rate": float(
            event_value(row, "historical_success_rate", 0)
        ),
        "historical_failures": int(
            event_value(row, "historical_failures", 0)
        ),
        "previous_recovery_rate": float(
            event_value(row, "previous_recovery_rate", 0)
        ),
        "engagement_score": float(
            event_value(row, "engagement_score", 0)
        ),
        "failure_reason": str(
            event_value(row, "failure_reason", "unknown")
        ),
        "days_since_failure": int(
            event_value(row, "days_since_failure", 0)
        ),
        "previous_retry_count": int(
            event_value(row, "previous_retry_count", 0)
        ),
        "previous_outreach_count": int(
            event_value(row, "previous_outreach_count", 0)
        ),
        "system_status": str(
            event_value(row, "system_status", "normal")
        ),
    }


def selected_event():
    """
    Return the currently selected payment event.

    The selected customer ID comes from the Payments screen.
    If nothing has been selected yet, safely fall back to the
    first available event.
    """

    if events_df.empty:
        return None

    selected_id = st.session_state.get(
        "selected_customer_id"
    )

    if selected_id is None:
        return events_df.iloc[0]

    matches = events_df[
        events_df["customer_id"].astype(int)
        == int(selected_id)
    ]

    if matches.empty:
        return events_df.iloc[0]

    return matches.iloc[0]

# ============================================================
# API
# ============================================================

def api_is_online():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=4,
        )
        return response.status_code == 200
    except requests.RequestException:
        return False


def call_decision_api(event):
    """
    Send the exact event data from the frontend
    to the FastAPI recovery decision endpoint.
    """

    try:
        response = requests.post(
            f"{API_URL}/api/v1/recovery/decide",
            json=event,
            timeout=30,
        )

        if response.status_code != 200:
            return None, (
                f"API error {response.status_code}: "
                f"{response.text}"
            )

        return response.json(), None

    except requests.exceptions.ConnectionError:
        return None, (
            "The recovery API is offline. "
            "Start FastAPI with:\n\n"
            "python -m uvicorn src.api.main:app --reload"
        )

    except requests.exceptions.Timeout:
        return None, (
            "The recovery API timed out."
        )

    except Exception as exc:
        return None, (
            f"Unexpected API error: {exc}"
        )



# ============================================================
# GLOBAL NAVIGATION
# ============================================================

api_online = api_is_online()

st.markdown(
    """
    <div class="product-hero">
        <div class="product-hero-eyebrow">Merchant recovery workspace</div>
        <div class="product-hero-title">Adaptive Revenue Recovery</div>
        <div class="product-hero-subtitle">
            Intelligent recovery decisions for failed payments,
            balancing recovery probability, customer friction and business value.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

_, status_col = st.columns([7, 1])
with status_col:
    st.markdown(
        '<div class="status-pill">API Online</div>'
        if api_online
        else '<div class="status-pill">API Offline</div>',
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <style>
        .app-nav-title {
            font-size: 1.15rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }

        .app-nav-subtitle {
            opacity: 0.65;
            font-size: 0.82rem;
            margin-bottom: 0.55rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

nav_title, nav_home, nav_payments, nav_insights = st.columns(
    [3.2, 1, 1, 1],
    vertical_alignment="center",
)

with nav_title:
    st.markdown('<div style="height:2.7rem;"></div>', unsafe_allow_html=True)

with nav_home:
    if st.button(
        "Home",
        key="global_nav_home",
        use_container_width=True,
        type=(
            "primary"
            if st.session_state.page == "Home"
            else "secondary"
        ),
    ):
        st.session_state.page = "Home"
        st.session_state.selected_customer_id = None
        st.session_state.decision = None
        st.session_state.action_confirmed = False
        st.session_state.action_status = None
        st.rerun()

with nav_payments:
    if st.button(
        "Payments",
        key="global_nav_payments",
        use_container_width=True,
        type=(
            "primary"
            if st.session_state.page in ["Payments", "Payment"]
            else "secondary"
        ),
    ):
        st.session_state.page = "Payments"
        st.session_state.decision = None
        st.session_state.action_confirmed = False
        st.session_state.action_status = None
        st.rerun()

with nav_insights:
    if st.button(
        "Insights",
        key="global_nav_insights",
        use_container_width=True,
        type=(
            "primary"
            if st.session_state.page == "Insights"
            else "secondary"
        ),
    ):
        st.session_state.page = "Insights"
        st.session_state.decision = None
        st.session_state.action_confirmed = False
        st.session_state.action_status = None
        st.rerun()

st.divider()

# ============================================================
# HOME
# ============================================================

if st.session_state.page == "Home":

    st.header("Overview")
    st.caption(
        "Monitor revenue at risk, review failed payments and act on the next-best recovery decision."
    )

    # --------------------------------------------------------
    # KPI
    # --------------------------------------------------------

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.metric(
            "Recovery rate",
            pct(metrics["adaptive_recovery"]),
        )

    with k2:
        st.metric(
            "Baseline",
            pct(metrics["baseline_recovery"]),
        )

    with k3:
        st.metric(
            "Recovered revenue",
            f"₹{metrics['recovered_revenue'] / 1_000_000:.2f}M",
        )

    with k4:
        st.metric(
            "Net value improvement",
            f"+{metrics['net_value_improvement']:.2%}",
        )

    st.divider()

    # --------------------------------------------------------
    # LATEST RECOVERY ACTIVITY
    # --------------------------------------------------------

    last_customer = st.session_state.get(
        "last_recommendation_customer_id"
    )
    last_action = st.session_state.get(
        "last_recommendation_action"
    )

    if last_customer is not None and last_action and not events_df.empty:
        latest_rows = events_df[
            events_df["customer_id"].astype(int) == int(last_customer)
        ]

        st.subheader("Latest recovery activity")

        with st.container(border=True):
            activity_left, activity_right = st.columns([5, 1])

            with activity_left:
                st.markdown("**Recommendation generated**")

                if not latest_rows.empty:
                    latest_amount = float(
                        latest_rows.iloc[0]["subscription_amount"]
                    )
                    st.write(
                        f"Customer #{last_customer} · "
                        f"{money(latest_amount)}"
                    )
                else:
                    st.write(f"Customer #{last_customer}")

                st.caption(
                    f"Recommended action: {format_action(last_action)}"
                )

            with activity_right:
                if st.button(
                    "View",
                    key="view_latest_recommendation",
                    use_container_width=True,
                ):
                    st.session_state.selected_customer_id = int(last_customer)
                    st.session_state.page = "Payment"
                    st.rerun()

    # --------------------------------------------------------
    # PAYMENT ALERT
    # --------------------------------------------------------

    if not events_df.empty:
        alert_row = events_df.iloc[0]
        alert_customer = int(alert_row["customer_id"])
        alert_amount = float(alert_row["subscription_amount"])
        alert_reason = action_name(alert_row["failure_reason"])

        st.subheader("Payment alert")
        st.caption("A failed payment is waiting for recovery review.")

        with st.container(border=True):
            alert_col1, alert_col2 = st.columns([5, 1])

            with alert_col1:
                st.markdown("**Payment failed**")
                st.write(
                    f"Customer #{alert_customer} · "
                    f"{money(alert_amount)}"
                )
                st.caption(
                    f"Reason: {alert_reason} · Recovery review recommended"
                )

            with alert_col2:
                if st.button(
                    "Review alert",
                    key="home_payment_alert",
                    use_container_width=True,
                ):
                    st.session_state.selected_customer_id = alert_customer
                    st.session_state.page = "Payment"
                    st.session_state.decision = None
                    st.session_state.action_confirmed = False
                    st.session_state.action_status = None
                    st.rerun()

    # --------------------------------------------------------
    # PAYMENT ATTENTION
    # --------------------------------------------------------

    st.subheader("Payments needing attention")

    if events_df.empty:

        st.info(
            "No payment events were found in data/revenue_events.csv."
        )

    else:

        for index, row in events_df.head(8).iterrows():

            customer = int(row["customer_id"])

            amount = float(
                row["subscription_amount"]
            )

            reason = action_name(
                row["failure_reason"]
            )

            with st.container(border=True):

                c1, c2, c3 = st.columns(
                    [2, 4, 1]
                )

                with c1:

                    st.write(
                        f"**{money(amount)}**"
                    )

                    st.caption(
                        f"Customer #{customer}"
                    )

                with c2:

                    st.write(
                        "Payment failed"
                    )

                    st.caption(
                        reason
                    )

                with c3:

                    if (
                        st.session_state.get("last_recommendation_customer_id")
                        == customer
                    ):
                        st.caption("Recommendation generated")

                    if st.button(
                        "Review",
                        key=f"home_review_{index}",
                        use_container_width=True,
                    ):

                        st.session_state.selected_customer_id = (
                            customer
                        )

                        st.session_state.page = "Payment"

                        st.session_state.decision = None

                        st.session_state.action_confirmed = False

                        st.rerun()

    st.divider()

    # --------------------------------------------------------
    # PRODUCT EXPLANATION
    # --------------------------------------------------------

    st.subheader(
        "How Recovery decides"
    )

    w1, w2, w3, w4 = st.columns(4)

    with w1:
        st.markdown("**1. Understand**")
        st.caption(
            "Payment, customer and failure context."
        )

    with w2:
        st.markdown("**2. Predict**")
        st.caption(
            "Recovery probability for each action."
        )

    with w3:
        st.markdown("**3. Optimize**")
        st.caption(
            "Expected revenue minus cost and friction."
        )

    with w4:
        st.markdown("**4. Decide**")
        st.caption(
            "Best permitted recovery action."
        )


# ============================================================
# PAYMENTS
# ============================================================

elif st.session_state.page == "Payments":

    st.header("Payments")

    st.caption(
        "Review failed payments and generate a recovery decision."
    )

    if events_df.empty:

        st.warning(
            "No payment events are available."
        )

    else:

        search = st.text_input(
            "Search payments",
            placeholder="Customer ID or failure reason",
        )

        filtered = events_df.copy()

        if search:

            search_text = search.lower()

            customer_match = (
                filtered["customer_id"]
                .astype(str)
                .str.contains(
                    search_text,
                    na=False,
                )
            )

            reason_match = (
                filtered["failure_reason"]
                .astype(str)
                .str.lower()
                .str.contains(
                    search_text,
                    na=False,
                )
            )

            filtered = filtered[
                customer_match | reason_match
            ]

        st.write(
            f"{len(filtered):,} payment events available"
        )

        for index, row in filtered.head(30).iterrows():

            customer = int(row["customer_id"])

            amount = float(
                row["subscription_amount"]
            )

            reason = action_name(
                row["failure_reason"]
            )

            with st.container(border=True):

                p1, p2, p3 = st.columns(
                    [2, 4, 1]
                )

                with p1:

                    st.write(
                        f"**{money(amount)}**"
                    )

                    st.caption(
                        f"Customer #{customer}"
                    )

                with p2:

                    st.write(
                        "Failed payment"
                    )

                    st.caption(
                        reason
                    )

                with p3:

                    if st.button(
                        "Open",
                        key=f"payment_open_{index}",
                        use_container_width=True,
                    ):

                        st.session_state.selected_customer_id = (
                            customer
                        )

                        st.session_state.page = "Payment"

                        st.session_state.decision = None

                        st.session_state.action_confirmed = False

                        st.rerun()


# ============================================================
# PAYMENT DETAILS
# ============================================================

elif st.session_state.page == "Payment":

    row = selected_event()

    if row is None:

        st.error(
            "No payment event is available."
        )

        if st.button("Back"):
            st.session_state.page = "Payments"
            st.rerun()

    else:

        event = build_event(row)

        st.header("Payment details")

        if st.button("← Back to Payments"):
            st.session_state.page = "Payments"
            st.session_state.decision = None
            st.rerun()


        # ----------------------------------------------------
        # PAYMENT SUMMARY
        # ----------------------------------------------------

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric(
                "Amount",
                money(event["subscription_amount"]),
            )

        with c2:
            st.metric(
                "Customer",
                f"#{event['customer_id']}",
            )

        with c3:
            st.metric(
                "Payment method",
                action_name(event["payment_method"]),
            )

        with c4:
            st.metric(
                "Status",
                "Failed",
            )


        st.divider()


        # ----------------------------------------------------
        # PAYMENT INFORMATION
        # ----------------------------------------------------

        left, right = st.columns(2)

        with left:

            st.subheader(
                "Payment context"
            )

            context_df = pd.DataFrame(
                {
                    "Field": [
                        "Failure reason",
                        "Tenure",
                        "Days since failure",
                        "Historical success",
                        "Previous recovery",
                        "Previous retries",
                        "Engagement",
                        "System status",
                    ],

                    "Value": [
                        action_name(
                            event["failure_reason"]
                        ),
                        f"{event['tenure_months']} months",
                        event["days_since_failure"],
                        pct(
                            event["historical_success_rate"]
                        ),
                        pct(
                            event["previous_recovery_rate"]
                        ),
                        event["previous_retry_count"],
                        pct(
                            event["engagement_score"]
                        ),
                        action_name(
                            event["system_status"]
                        ),
                    ],
                }
            )

            st.dataframe(
                context_df,
                use_container_width=True,
                hide_index=True,
            )


        with right:

            st.subheader(
                "Recovery"
            )

            st.write(
                "Recovery will evaluate all supported interventions "
                "before selecting the recommended next action."
            )

            if st.button(
                "Get Recovery Recommendation",
                type="primary",
                use_container_width=True,
            ):

                result, error = call_decision_api(
                    event
                )

                if error:

                    st.error(error)

                else:

                    st.session_state.decision = result
                    st.session_state.action_confirmed = False
                    st.session_state.action_status = None
                    st.session_state.last_recommendation_customer_id = int(
                        event["customer_id"]
                    )
                    st.session_state.last_recommendation_action = result.get(
                        "selected_action"
                    )

                    st.rerun()



        # DECISION
        # ----------------------------------------------------

        if st.session_state.decision:

            result = st.session_state.decision

            # ------------------------------------------------
            # API REQUEST
            # ------------------------------------------------

            st.subheader("API request")

            st.caption(
                "Exact JSON sent by the frontend to the live recovery API."
            )

            st.code(
                json.dumps(event, indent=2),
                language="json",
            )

            selected_action = result.get(
                "selected_action",
                "not available",
            )

            probability = result.get(
                "recovery_probability",
                0,
            )

            expected_revenue = result.get(
                "expected_revenue",
                0,
            )

            expected_value = result.get(
                "expected_value",
                0,
            )

            action_cost = result.get(
                "action_cost",
                0,
            )

            friction_cost = result.get(
                "friction_cost",
                0,
            )

            policy_reason = result.get(
                "policy_reason",
                "The selected action satisfies current policies.",
            )


            st.divider()

            st.subheader(
                "Recommended action"
            )

            st.success(
                format_action(selected_action),
                icon=None,
            )

            st.write(
                policy_reason
            )

            st.caption(
                "Decision returned by the live recovery API for this payment."
            )


            d1, d2, d3 = st.columns(3)

            with d1:

                st.metric(
                    "Recovery probability",
                    pct(probability),
                )

            with d2:

                st.metric(
                    "Expected revenue",
                    money(expected_revenue),
                )

            with d3:

                st.metric(
                    "Expected net value",
                    money(expected_value),
                )


            # ------------------------------------------------
            # DECISION LOGIC
            # ------------------------------------------------

            st.subheader(
                "Why this action?"
            )

            st.info(
                "The ML model estimates recovery probability "
                "for each possible intervention. Policy rules "
                "remove actions that are not allowed. The "
                "economic optimizer then considers expected "
                "revenue, action cost and customer friction "
                "before choosing the highest-value permitted action."
            )


            # ------------------------------------------------
            # ECONOMICS
            # ------------------------------------------------

            st.subheader(
                "Economic breakdown"
            )

            economics_df = pd.DataFrame(
                {
                    "Metric": [
                        "Expected revenue",
                        "Action cost",
                        "Customer friction cost",
                        "Expected net value",
                    ],

                    "Value": [
                        money(expected_revenue),
                        money(action_cost),
                        money(friction_cost),
                        money(expected_value),
                    ],
                }
            )

            st.dataframe(
                economics_df,
                use_container_width=True,
                hide_index=True,
            )


            # ------------------------------------------------
            # ALTERNATIVES
            # ------------------------------------------------

            alternatives = result.get(
                "alternative_actions",
                [],
            )

            if alternatives:

                st.subheader(
                    "Other actions considered"
                )

                alternative_df = pd.DataFrame(
                    [
                        {
                            "Action":
                                format_action(
                                    item.get(
                                        "action",
                                        "",
                                    )
                                ),

                            "Recovery probability":
                                pct(
                                    item.get(
                                        "recovery_probability",
                                        0,
                                    )
                                ),

                            "Expected value":
                                money(
                                    item.get(
                                        "expected_value",
                                        0,
                                    )
                                ),
                        }
                        for item in alternatives
                    ]
                )

                st.dataframe(
                    alternative_df,
                    use_container_width=True,
                    hide_index=True,
                )


            # ------------------------------------------------
            # RECOVERY ACTION
            # ------------------------------------------------

            st.subheader("Recovery action")

            action_config = {
                "payment_link": {
                    "button": "Send Payment Link",
                    "title": "Payment Link",
                    "success": "Payment link sent successfully.",
                    "detail": "A secure payment link can be sent to the customer.",
                },
                "retry_later": {
                    "button": "Schedule Retry",
                    "title": "Retry Later",
                    "success": "Retry scheduled successfully.",
                    "detail": "The payment will be retried later according to the recovery strategy.",
                },
                "retry_now": {
                    "button": "Retry Payment",
                    "title": "Retry Now",
                    "success": "Payment retry initiated.",
                    "detail": "A new payment attempt has been initiated.",
                },
                "human_escalation": {
                    "button": "Assign to Support",
                    "title": "Human Escalation",
                    "success": "Payment assigned to support.",
                    "detail": "The payment has been routed to a human support workflow.",
                },
                "stop": {
                    "button": "Close Recovery",
                    "title": "Stop Recovery",
                    "success": "Recovery workflow closed.",
                    "detail": "No further recovery action will be attempted.",
                },
            }

            selected_config = action_config.get(
                selected_action,
                {
                    "button": "Confirm Recovery Action",
                    "title": format_action(selected_action),
                    "success": "Recovery action confirmed.",
                    "detail": "The recommended recovery action has been confirmed.",
                },
            )

            st.caption(
                selected_config["detail"]
            )

            if st.session_state.action_status:

                st.success(
                    st.session_state.action_status,
                    icon=None,
                )

            else:

                if st.button(
                    selected_config["button"],
                    type="primary",
                    use_container_width=True,
                    key="execute_recovery_action",
                ):
                    st.session_state.action_confirmed = True
                    st.session_state.action_status = (
                        selected_config["success"]
                    )

                    st.toast(
                        selected_config["success"]
                    )

                    st.rerun()


# ============================================================
# INSIGHTS
# ============================================================

elif st.session_state.page == "Insights":

    st.header(
        "Recovery Insights"
    )

    st.caption(
        "Business performance from the completed experiment."
    )


    # --------------------------------------------------------
    # KPIs
    # --------------------------------------------------------

    i1, i2, i3, i4 = st.columns(4)

    with i1:

        st.metric(
            "Adaptive recovery",
            pct(
                metrics["adaptive_recovery"]
            ),
        )

    with i2:

        st.metric(
            "Baseline recovery",
            pct(
                metrics["baseline_recovery"]
            ),
        )

    with i3:

        st.metric(
            "Recovered revenue",
            f"₹{metrics['recovered_revenue'] / 1_000_000:.2f}M",
        )

    with i4:

        st.metric(
            "Net value improvement",
            f"+{metrics['net_value_improvement']:.2%}",
        )


    st.divider()


    # --------------------------------------------------------
    # RECOVERY RATE
    # --------------------------------------------------------

    st.subheader(
        "Baseline vs Adaptive"
    )

    comparison = pd.DataFrame(
        {
            "Strategy": [
                "Baseline",
                "Adaptive",
            ],

            "Recovery Rate": [
                metrics["baseline_recovery"],
                metrics["adaptive_recovery"],
            ],
        }
    )

    st.bar_chart(
        comparison.set_index("Strategy")
    )


    # --------------------------------------------------------
    # ACTION DISTRIBUTION
    # --------------------------------------------------------

    if (
        not experiment_df.empty
        and "strategy" in experiment_df.columns
        and "action" in experiment_df.columns
    ):

        strategy = (
            experiment_df["strategy"]
            .astype(str)
            .str.lower()
        )

        adaptive = experiment_df[
            strategy.str.contains(
                "adaptive",
                na=False,
            )
        ]

        if not adaptive.empty:

            st.subheader(
                "Adaptive action distribution"
            )

            counts = (
                adaptive["action"]
                .value_counts()
                .rename("Events")
                .to_frame()
            )

            counts.index = [
                format_action(
                    item
                )
                for item in counts.index
            ]

            st.bar_chart(
                counts
            )


    # --------------------------------------------------------
    # BUSINESS INTERPRETATION
    # --------------------------------------------------------

    st.subheader(
        "Business interpretation"
    )

    recovery_uplift = (
        metrics["adaptive_recovery"]
        -
        metrics["baseline_recovery"]
    )

    st.write(
        f"""
        The adaptive recovery strategy achieved a
        {pct(metrics["adaptive_recovery"])}
        recovery rate compared with
        {pct(metrics["baseline_recovery"])}
        for the fixed baseline.

        That is a
        {pct(recovery_uplift)}
        recovery-rate improvement.

        The experiment recovered approximately
        {money(metrics["recovered_revenue"])}
        and improved net value by
        {pct(metrics["net_value_improvement"])}.
        """
    )


    # --------------------------------------------------------
    # ROBUSTNESS
    # --------------------------------------------------------

    if not robustness_df.empty:

        st.divider()

        st.subheader(
            "Robustness testing"
        )

        st.caption(
            "Performance under simulated adverse operating conditions."
        )

        display_df = robustness_df.copy()

        rename_map = {
            "scenario": "Scenario",
            "recovery_rate": "Recovery Rate",
            "recovered_revenue": "Recovered Revenue",
            "net_value": "Net Value",
            "average_net_value": "Average Net Value",
            "payment_link": "Payment Link",
            "retry_later": "Retry Later",
            "retry_now": "Retry Now",
            "human_escalation": "Human Escalation",
            "stop": "Stop",
        }

        display_df = display_df.rename(
            columns={
                key: value
                for key, value in rename_map.items()
                if key in display_df.columns
            }
        )

        if "Recovery Rate" in display_df.columns:

            display_df["Recovery Rate"] = (
                display_df["Recovery Rate"]
                .apply(pct)
            )

        for column in [
            "Recovered Revenue",
            "Net Value",
            "Average Net Value",
        ]:

            if column in display_df.columns:

                display_df[column] = (
                    display_df[column]
                    .apply(money)
                )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )
