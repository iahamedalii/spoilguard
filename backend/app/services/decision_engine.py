"""
Milestone 7: Decision Engine.

Turns (spoilage_risk, uncertainty, is_sensor_fault) into an action:
  NORMAL | WARN | MONITOR | REROUTE | FLAG_SENSOR_FAULT

Design principle: a sensor fault overrides everything else -- there's no
point acting on a risk score computed from a malfunctioning sensor. Beyond
that, the matrix reflects a simple idea: act decisively (REROUTE) only when
BOTH risk is high AND we're confident about it (low uncertainty). High risk
with high uncertainty gets closer monitoring instead of an expensive reroute
decision made on shaky grounds.
"""
from dataclasses import dataclass

# Risk-level thresholds: chosen to match the calibration transition band
# found in Milestone 5 (predictions below ~0.4 were observed as spoiled
# almost never; above ~0.6 almost always; the 0.4-0.6 band is the genuinely
# ambiguous zone where the reliability diagram's step function transitions).
RISK_LOW_MAX = 0.40
RISK_HIGH_MIN = 0.60

# Uncertainty-level thresholds: reused directly from Milestone 5's
# data-derived thresholds (33rd/67th percentile of validation-set MC
# Dropout uncertainty).
UNCERTAINTY_LOW_MAX = 0.0014
UNCERTAINTY_HIGH_MIN = 0.0254

DECISION_MATRIX = {
    # (risk_level, uncertainty_level) -> action
    ("HIGH", "LOW"): "REROUTE",
    ("HIGH", "MEDIUM"): "WARN",
    ("HIGH", "HIGH"): "MONITOR",
    ("MEDIUM", "LOW"): "WARN",
    ("MEDIUM", "MEDIUM"): "MONITOR",
    ("MEDIUM", "HIGH"): "MONITOR",
    ("LOW", "LOW"): "NORMAL",
    ("LOW", "MEDIUM"): "NORMAL",
    ("LOW", "HIGH"): "NORMAL",
}


@dataclass
class Decision:
    risk_level: str
    uncertainty_level: str
    action: str
    event_description: str


def classify_risk(risk: float) -> str:
    if risk < RISK_LOW_MAX:
        return "LOW"
    if risk >= RISK_HIGH_MIN:
        return "HIGH"
    return "MEDIUM"


def classify_uncertainty(uncertainty: float) -> str:
    if uncertainty <= UNCERTAINTY_LOW_MAX:
        return "LOW"
    if uncertainty >= UNCERTAINTY_HIGH_MIN:
        return "HIGH"
    return "MEDIUM"


def decide(spoilage_risk: float, uncertainty: float, is_sensor_fault: bool) -> Decision:
    if is_sensor_fault:
        return Decision(
            risk_level="N/A",
            uncertainty_level="N/A",
            action="FLAG_SENSOR_FAULT",
            event_description="Reading flagged as a sensor fault (stuck value or implausible reading) -- prediction skipped.",
        )

    risk_level = classify_risk(spoilage_risk)
    uncertainty_level = classify_uncertainty(uncertainty)
    action = DECISION_MATRIX[(risk_level, uncertainty_level)]

    descriptions = {
        "REROUTE": f"High spoilage risk ({spoilage_risk:.2f}) with high confidence (uncertainty={uncertainty:.4f}) -- initiating reroute.",
        "WARN": f"Risk={risk_level} ({spoilage_risk:.2f}), uncertainty={uncertainty_level} -- alerting operator, no automatic reroute yet.",
        "MONITOR": f"Risk={risk_level} ({spoilage_risk:.2f}) but uncertainty={uncertainty_level} -- monitoring closely before acting.",
        "NORMAL": f"Risk={risk_level} ({spoilage_risk:.2f}) -- shipment within normal parameters.",
    }

    return Decision(
        risk_level=risk_level,
        uncertainty_level=uncertainty_level,
        action=action,
        event_description=descriptions[action],
    )
