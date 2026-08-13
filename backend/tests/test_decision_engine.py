"""Unit tests for the decision engine (Milestone 7)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.decision_engine import decide, classify_risk, classify_uncertainty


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
