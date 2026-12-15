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

HYSTERESIS_ENTER_M = 2
HYSTERESIS_EXIT_K = 2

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


def hysteresis_state(history, enter_m=HYSTERESIS_ENTER_M, exit_k=HYSTERESIS_EXIT_K):
    """Replay (in_reroute, enter_run, exit_run) over chronological
    (spoilage_risk, uncertainty, is_sensor_fault) readings.

    Entry requires M consecutive non-faulty readings with risk >= 0.60 and
    uncertainty <= 0.0014. Once in REROUTE, exit requires K consecutive
    non-faulty readings with risk < 0.60 (uncertainty is ignored).
    Sensor faults carry no information and hold the current state.
    """
    in_reroute = False
    enter_run = 0
    exit_run = 0
    for risk, unc, is_fault in history:
        if is_fault:
            continue
        high = risk >= RISK_HIGH_MIN
        confident_high = high and (unc <= UNCERTAINTY_LOW_MAX)
        if not in_reroute:
            enter_run = enter_run + 1 if confident_high else 0
            if enter_run >= enter_m:
                in_reroute = True
                exit_run = 0
        else:
            exit_run = exit_run + 1 if not high else 0
            if exit_run >= exit_k:
                in_reroute = False
                enter_run = 0
    return in_reroute, enter_run, exit_run


def decide_with_hysteresis(
    spoilage_risk: float,
    uncertainty: float,
    is_sensor_fault: bool,
    prior_history=(),
    enter_m: int = HYSTERESIS_ENTER_M,
    exit_k: int = HYSTERESIS_EXIT_K,
) -> Decision:
    """Apply the asymmetric hysteresis rule (M=2 entry, K=2 exit) on top of decide()."""
    if is_sensor_fault:
        return decide(spoilage_risk, uncertainty, is_sensor_fault=True)

    base = decide(spoilage_risk, uncertainty, is_sensor_fault=False)
    now_in_reroute, enter_run, _ = hysteresis_state(
        list(prior_history) + [(spoilage_risk, uncertainty, False)],
        enter_m=enter_m,
        exit_k=exit_k,
    )

    if now_in_reroute:
        if base.action != "REROUTE":
            return Decision(
                risk_level=base.risk_level,
                uncertainty_level=base.uncertainty_level,
                action="REROUTE",
                event_description=(
                    f"Hysteresis maintaining REROUTE (risk={spoilage_risk:.2f}, "
                    f"uncertainty={uncertainty:.4f}; requires K={exit_k} readings < {RISK_HIGH_MIN:.2f} to exit)."
                ),
            )
        return base

    if base.action == "REROUTE":
        return Decision(
            risk_level=base.risk_level,
            uncertainty_level=base.uncertainty_level,
            action="WARN",
            event_description=(
                f"Risk={base.risk_level} ({spoilage_risk:.2f}), uncertainty={base.uncertainty_level} "
                f"-- hysteresis {enter_run}/{enter_m} before automatic reroute."
            ),
        )

    return base
