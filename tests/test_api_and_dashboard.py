"""Integration tests for api/main.py and Streamlit app.py."""

from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app as api_app

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_api_predict_risk_existing_and_new_applicant() -> None:
    with TestClient(api_app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["gnn_loaded"] is True

        # Existing contagion-win borrower
        res_existing = client.post(
            "/predict-risk",
            json={"borrower_id": 22354, "explainer_epochs": 15},
        )
        assert res_existing.status_code == 200
        b = res_existing.json()
        assert b["borrower_id"] == 22354
        assert "tabular_risk" in b and "gnn_risk" in b
        assert "audit_summary" in b and len(b["audit_summary"]) > 20

        # New inductive applicant with defaulted peer connections
        res_new = client.post(
            "/predict-risk",
            json={
                "applicant": {
                    "person_age": 30,
                    "person_income": 65000,
                    "person_home_ownership": "OWN",
                    "person_emp_length": 6,
                    "loan_intent": "VENTURE",
                    "loan_grade": "B",
                    "loan_amnt": 9000,
                    "loan_int_rate": 10.5,
                    "loan_percent_income": 0.14,
                    "cb_person_default_on_file": "N",
                    "cb_person_cred_hist_length": 5,
                    "connected_borrower_ids": [22354, 5300],
                    "merchant_id": 81,
                }
            },
        )
        assert res_new.status_code == 200
        nb = res_new.json()
        assert nb["mode"] == "new_applicant"
        assert 0.0 <= nb["gnn_risk"]["probability"] <= 1.0


def test_api_simulate_shock_and_metrics() -> None:
    with TestClient(api_app) as client:
        shock = client.post(
            "/simulate-shock",
            json={
                "target_node_type": "merchant",
                "target_node_id": 81,
                "shock_intensity": 1.2,
                "max_hops": 3,
            },
        )
        assert shock.status_code == 200
        sb = shock.json()
        assert sb["total_connected_borrowers"] > 0
        assert "affected_borrowers" in sb

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        mb = metrics.json()
        assert len(mb["benchmark"]["models"]) >= 4


def test_streamlit_dashboard_renders_without_exception() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception
    assert len(at.metric) >= 5
