"""API and model integration tests for Explainable Credit Risk Assessment."""

from fastapi.testclient import TestClient

from main import app


LOW_RISK_SAMPLE = {
    "person_age": 32,
    "person_income": 75000,
    "person_home_ownership": "OWN",
    "person_emp_length": 8,
    "loan_intent": "EDUCATION",
    "loan_grade": "A",
    "loan_amnt": 8000,
    "loan_int_rate": 7.5,
    "loan_percent_income": 0.11,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 7,
}

HIGH_RISK_SAMPLE = {
    "person_age": 23,
    "person_income": 28000,
    "person_home_ownership": "RENT",
    "person_emp_length": 1,
    "loan_intent": "DEBTCONSOLIDATION",
    "loan_grade": "E",
    "loan_amnt": 16000,
    "loan_int_rate": 17.5,
    "loan_percent_income": 0.57,
    "cb_person_default_on_file": "Y",
    "cb_person_cred_hist_length": 2,
}


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert isinstance(body["threshold"], float)
        assert 0.0 < body["threshold"] < 1.0


def test_predict_low_and_high_risk_with_shap() -> None:
    with TestClient(app) as client:
        low_res = client.post("/predict", json=LOW_RISK_SAMPLE)
        assert low_res.status_code == 200
        low_body = low_res.json()
        assert low_body["default_prediction"] == 0
        assert low_body["Result"] == "Low Risk"
        assert 0.0 <= low_body["default_probability"] <= 1.0
        assert len(low_body["shap_contributions"]) == 11

        high_res = client.post("/predict", json=HIGH_RISK_SAMPLE)
        assert high_res.status_code == 200
        high_body = high_res.json()
        assert high_body["default_prediction"] == 1
        assert high_body["Result"] == "High Risk"
        assert high_body["default_probability"] > low_body["default_probability"]
        assert len(high_body["shap_contributions"]) == 11

        # Verify contributions are sorted descending by absolute magnitude
        mags = [abs(item["shap_value"]) for item in high_body["shap_contributions"]]
        assert mags == sorted(mags, reverse=True)


def test_validation_rejects_invalid_applicant() -> None:
    with TestClient(app) as client:
        bad_age = {**LOW_RISK_SAMPLE, "person_age": 15}
        assert client.post("/predict", json=bad_age).status_code == 422

        bad_emp = {**LOW_RISK_SAMPLE, "person_age": 20, "person_emp_length": 15}
        assert client.post("/predict", json=bad_emp).status_code == 422

        bad_grade = {**LOW_RISK_SAMPLE, "loan_grade": "Z"}
        assert client.post("/predict", json=bad_grade).status_code == 422


def test_loan_currency_conversion_matches_usd() -> None:
    with TestClient(app) as client:
        usd_res = client.post(
            "/predict",
            json={
                **LOW_RISK_SAMPLE,
                "income_currency": "USD",
                "person_income": 75000,
                "loan_currency": "USD",
                "loan_amnt": 10000,
            },
        )
        inr_res = client.post(
            "/predict",
            json={
                **LOW_RISK_SAMPLE,
                "income_currency": "INR",
                "person_income": 6375000,
                "loan_currency": "INR",
                "loan_amnt": 850000,
            },
        )
        assert usd_res.status_code == 200
        assert inr_res.status_code == 200
        assert inr_res.json()["person_income_usd"] == 75000.0
        assert inr_res.json()["loan_amnt_usd"] == 10000.0
        assert abs(usd_res.json()["default_probability"] - inr_res.json()["default_probability"]) < 1e-6


def test_static_frontend_served() -> None:
    with TestClient(app) as client:
        res = client.get("/")
        assert res.status_code == 200
        assert "Credit Risk Assessment" in res.text
