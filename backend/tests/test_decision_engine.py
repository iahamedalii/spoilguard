"""Unit tests for the decision engine (Milestone 7)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.decision_engine import (
    decide, decide_with_hysteresis, hysteresis_state, classify_risk, classify_uncertainty,
)


class TestClassifyRisk:
    def test_low_risk(self):
        assert classify_risk(0.1) == "LOW"
        assert classify_risk(0.39) == "LOW"

    def test_medium_risk(self):
        assert classify_risk(0.40) == "MEDIUM"
        assert classify_risk(0.55) == "MEDIUM"
        assert classify_risk(0.59) == "MEDIUM"

    def test_high_risk(self):
        assert classify_risk(0.60) == "HIGH"
        assert classify_risk(0.99) == "HIGH"


class TestClassifyUncertainty:
    def test_low_uncertainty(self):
        assert classify_uncertainty(0.0) == "LOW"
        assert classify_uncertainty(0.0014) == "LOW"

    def test_medium_uncertainty(self):
        assert classify_uncertainty(0.01) == "MEDIUM"

    def test_high_uncertainty(self):
        assert classify_uncertainty(0.0254) == "HIGH"
        assert classify_uncertainty(0.5) == "HIGH"


class TestDecide:
    def test_sensor_fault_overrides_everything(self):
        """A sensor fault must override REROUTE-level risk/uncertainty."""
        d = decide(spoilage_risk=0.99, uncertainty=0.0001, is_sensor_fault=True)
        assert d.action == "FLAG_SENSOR_FAULT"

    def test_high_risk_low_uncertainty_reroutes(self):
        d = decide(spoilage_risk=0.9, uncertainty=0.001, is_sensor_fault=False)
        assert d.risk_level == "HIGH"
        assert d.uncertainty_level == "LOW"
        assert d.action == "REROUTE"

    def test_high_risk_high_uncertainty_monitors_not_reroutes(self):
        """Core safety property: never auto-reroute on shaky confidence."""
        d = decide(spoilage_risk=0.9, uncertainty=0.5, is_sensor_fault=False)
        assert d.risk_level == "HIGH"
        assert d.action == "MONITOR"
        assert d.action != "REROUTE"

    def test_low_risk_always_normal(self):
        for unc in [0.0, 0.01, 0.5]:
            d = decide(spoilage_risk=0.1, uncertainty=unc, is_sensor_fault=False)
            assert d.action == "NORMAL"

    def test_boundary_values(self):
        """Exact threshold boundaries (0.40, 0.60) behave as documented."""
        assert classify_risk(0.399999) == "LOW"
        assert classify_risk(0.400000) == "MEDIUM"
        assert classify_risk(0.599999) == "MEDIUM"
        assert classify_risk(0.600000) == "HIGH"


class TestHysteresis:
    def test_requires_m_consecutive_readings_to_enter_reroute(self):
        # First confident high reading waits as WARN (1/2)
        d1 = decide_with_hysteresis(0.85, 0.0005, False, prior_history=[])
        assert d1.action == "WARN"

        # Second consecutive confident high reading triggers REROUTE (2/2)
        d2 = decide_with_hysteresis(0.85, 0.0005, False, prior_history=[(0.85, 0.0005, False)])
        assert d2.action == "REROUTE"

    def test_noisy_uncertainty_does_not_cancel_active_reroute(self):
        prior = [(0.85, 0.0005, False), (0.85, 0.0005, False)]
        # Risk stays high, uncertainty spikes -> hysteresis holds REROUTE
        d3 = decide_with_hysteresis(0.85, 0.05, False, prior_history=prior)
        assert d3.action == "REROUTE"

    def test_requires_k_consecutive_low_risk_readings_to_exit(self):
        prior = [(0.85, 0.0005, False), (0.85, 0.0005, False)]
        # One reading below 0.60 still holds REROUTE (exit 1/2)
        d3 = decide_with_hysteresis(0.45, 0.0005, False, prior_history=prior)
        assert d3.action == "REROUTE"

        # Second consecutive reading below 0.60 exits REROUTE (exit 2/2)
        d4 = decide_with_hysteresis(
            0.45, 0.0005, False, prior_history=prior + [(0.45, 0.0005, False)]
        )
        assert d4.action != "REROUTE"

    def test_sensor_fault_maintains_state(self):
        prior = [(0.85, 0.0005, False), (0.85, 0.0005, False), (0.0, 0.0, True)]
        in_reroute, _, _ = hysteresis_state(prior)
        assert in_reroute is True
        d_fault = decide_with_hysteresis(0.0, 0.0, True, prior_history=prior)
        assert d_fault.action == "FLAG_SENSOR_FAULT"
