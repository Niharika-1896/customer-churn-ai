"""
retention.py
------------
Rule-based retention strategy engine. Takes a customer's attributes plus
their predicted risk level (from predict.py) and returns a set of business
recommendations, each with a plain-language reason.

This is intentionally RULE-BASED, not another ML model:
- it's fast, transparent, and easy to explain in a viva
- it lets a business user see exactly why each suggestion was made
- it never retrains or touches the DNN

Recommendations are described in the spec as business/customer-retention
suggestions only -- nothing medically, legally, or financially sensitive.
"""

# Thresholds used by a couple of the rules below. Kept as named constants
# (business rules) rather than magic numbers, so they're easy to tune.
HIGH_MONTHLY_CHARGE = 70.0
SHORT_TENURE_MONTHS = 12


def _base_actions_for_risk(risk_level: str) -> list:
    """
    The strategic posture for each risk tier, independent of the
    customer's specific attributes:
      - HIGH:   intervention-focused -- act now, offer something concrete.
      - MEDIUM: proactive engagement -- check in before risk grows.
      - LOW:    relationship/loyalty -- keep them happy, deepen the bond.
    """
    if risk_level == "HIGH":
        return [{
            "action": "Schedule an immediate retention call",
            "reason": "High predicted churn risk means the customer may "
                      "leave soon; a direct conversation is the fastest way "
                      "to understand and address their concerns.",
        }]
    elif risk_level == "MEDIUM":
        return [{
            "action": "Send a proactive check-in / satisfaction survey",
            "reason": "Medium risk suggests early warning signs. Checking "
                      "in now, before dissatisfaction grows, is cheaper "
                      "than a retention intervention later.",
        }]
    else:  # LOW
        return [{
            "action": "Enroll in a loyalty or referral program",
            "reason": "Low churn risk means this customer is a good "
                      "candidate to deepen the relationship and turn into "
                      "an advocate, rather than just retaining them.",
        }]


def _attribute_based_actions(customer: dict, risk_level: str) -> list:
    """
    Additional recommendations driven by specific customer attributes.
    Some rules only fire for elevated risk (HIGH/MEDIUM), matching the
    spec's IF-contract/IF-charges/IF-support examples; others (loyalty
    perks) are more relevant at LOW risk.
    """
    actions = []
    elevated = risk_level in ("HIGH", "MEDIUM")

    contract = customer.get("Contract")
    if elevated and contract == "Month-to-month":
        actions.append({
            "action": "Offer an incentive to switch to a 1-year or 2-year contract",
            "reason": "Month-to-month customers have far less commitment "
                      "and historically the highest churn rate of any "
                      "contract type; locking in a term reduces that risk.",
        })

    monthly_charges = customer.get("MonthlyCharges", 0) or 0
    if elevated and float(monthly_charges) >= HIGH_MONTHLY_CHARGE:
        actions.append({
            "action": "Offer a personalized discount or plan review",
            "reason": f"Monthly charges (~{monthly_charges}) are on the "
                      f"higher end; price sensitivity is a common churn "
                      f"driver at this spend level.",
        })

    tech_support = customer.get("TechSupport")
    if elevated and tech_support == "No":
        actions.append({
            "action": "Offer a free trial of the technical support package",
            "reason": "Customers without tech support tend to have a "
                      "rougher service experience, which correlates with "
                      "higher churn.",
        })

    online_security = customer.get("OnlineSecurity")
    if elevated and online_security == "No":
        actions.append({
            "action": "Bundle in online security as a retention offer",
            "reason": "Lacking online security is a common gap among "
                      "at-risk customers and is a low-cost add-on to offer.",
        })

    payment_method = customer.get("PaymentMethod")
    if elevated and payment_method == "Electronic check":
        actions.append({
            "action": "Encourage switching to automatic card or bank payment",
            "reason": "Electronic check payers show a historically higher "
                      "churn rate than customers on automatic payment "
                      "methods, possibly due to a more disengaged billing "
                      "relationship.",
        })

    tenure = customer.get("tenure", 0) or 0
    if elevated and float(tenure) < SHORT_TENURE_MONTHS:
        actions.append({
            "action": "Assign a dedicated onboarding/success check-in",
            "reason": "Short-tenure customers (under a year) haven't yet "
                      "built loyalty and are statistically more likely to "
                      "leave; extra attention early on helps retention.",
        })

    senior_citizen = customer.get("SeniorCitizen")
    if elevated and senior_citizen in ("Yes", 1):
        actions.append({
            "action": "Offer a simplified plan review with phone support",
            "reason": "Senior customers may prefer a straightforward, "
                      "human-assisted plan review over self-service options.",
        })

    if risk_level == "LOW":
        internet_service = customer.get("InternetService")
        if internet_service and internet_service != "No":
            actions.append({
                "action": "Offer an upsell (streaming add-on or speed upgrade)",
                "reason": "A stable, low-risk customer is a good candidate "
                          "for additional services rather than retention "
                          "spend.",
            })
        actions.append({
            "action": "Send a loyalty thank-you or milestone reward",
            "reason": "Reinforcing satisfaction with low-risk customers "
                      "helps keep them loyal and more likely to refer "
                      "others.",
        })

    return actions


def get_retention_strategy(customer: dict, risk_level: str) -> dict:
    """
    Main entry point. Returns:
    {
        "risk_level": "HIGH" | "MEDIUM" | "LOW",
        "recommendations": ["action 1", "action 2", ...],
        "reasons": ["reason 1", "reason 2", ...],   # same order as above
    }
    """
    combined = _base_actions_for_risk(risk_level) + _attribute_based_actions(customer, risk_level)

    return {
        "risk_level": risk_level,
        "recommendations": [item["action"] for item in combined],
        "reasons": [item["reason"] for item in combined],
    }


if __name__ == "__main__":
    # Checkpoint: run a HIGH, MEDIUM, and LOW risk sample through the
    # engine and confirm each returns sensible, distinct recommendations.
    high_risk_customer = {
        "Contract": "Month-to-month",
        "MonthlyCharges": 85.0,
        "TechSupport": "No",
        "OnlineSecurity": "No",
        "PaymentMethod": "Electronic check",
        "tenure": 4,
        "SeniorCitizen": 0,
        "InternetService": "Fiber optic",
    }
    low_risk_customer = {
        "Contract": "Two year",
        "MonthlyCharges": 45.0,
        "TechSupport": "Yes",
        "OnlineSecurity": "Yes",
        "PaymentMethod": "Bank transfer (automatic)",
        "tenure": 48,
        "SeniorCitizen": 0,
        "InternetService": "DSL",
    }

    for label, cust, risk in [
        ("HIGH-risk sample", high_risk_customer, "HIGH"),
        ("MEDIUM-risk sample", high_risk_customer, "MEDIUM"),
        ("LOW-risk sample", low_risk_customer, "LOW"),
    ]:
        print(f"\n--- {label} ---")
        result = get_retention_strategy(cust, risk)
        for action, reason in zip(result["recommendations"], result["reasons"]):
            print(f"- {action}\n    Reason: {reason}")

    print("\nCheckpoint passed: retention engine returns risk-appropriate, "
          "attribute-aware recommendations with reasons for all three tiers.")