"""Integration tests for FinPulse AI FastAPI endpoints and dashboard serving."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from finpulse.api import create_app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    app = create_app(db_path=tmp_path / "api_test.db")
    return TestClient(app)


def test_dashboard_and_health_endpoints(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]
    assert "FinPulse AI" in home.text
    assert "#0f1115" in home.text


def test_parse_single_batch_and_csv_expenses(client: TestClient) -> None:
    # 1. Single SMS alert
    r1 = client.post(
        "/api/expenses/parse",
        json={
            "raw_text": "Rs. 450.00 debited from A/c XX1234 on 11-12-2026 to VPA swiggy@icici (UPI Ref 111)."
        },
    )
    assert r1.status_code == 201
    body1 = r1.json()
    assert body1["count"] == 1
    item = body1["expenses"][0]
    assert item["record"]["merchant"] == "Swiggy"
    assert item["record"]["amount"] == 450.0
    assert item["record"]["category"] == "FOOD_DINING"
    assert item["extraction_source"] == "rule"
    assert item["anomaly"]["is_anomaly"] is False

    # 2. Duplicate within 24h should be flagged
    r_dup = client.post(
        "/api/expenses/parse",
        json={"raw_text": "Paid Rs 450 to Swiggy via UPI on 11-12-2026."},
    )
    assert r_dup.status_code == 201
    dup_item = r_dup.json()["expenses"][0]
    assert dup_item["record"]["is_anomaly"] is True
    assert dup_item["anomaly"]["is_duplicate"] is True

    # 3. Batch multi-line SMS ingestion
    batch_text = "\n".join(
        [
            "INR 320.00 paid to Uber India on 10-12-2026 via UPI.",
            "Rs. 649.00 debited towards NETFLIX.COM on 09-12-2026 via NetBanking.",
        ]
    )
    r_batch = client.post("/api/expenses/parse", json={"raw_text": batch_text})
    assert r_batch.status_code == 201
    assert r_batch.json()["count"] == 2
    cats = [e["record"]["category"] for e in r_batch.json()["expenses"]]
    assert cats == ["TRANSPORT", "SUBSCRIPTIONS"]

    # 4. CSV with header row
    csv_payload = "\n".join(
        [
            "date,merchant,amount,payment_mode,currency",
            "2026-12-08,Blinkit,1250.00,UPI,INR",
            "2026-12-07,Apollo Pharmacy,680.00,Card,INR",
        ]
    )
    r_csv = client.post(
        "/api/expenses/parse",
        json={"raw_text": csv_payload, "is_csv": True},
    )
    assert r_csv.status_code == 201
    assert r_csv.json()["count"] == 2
    assert [e["record"]["category"] for e in r_csv.json()["expenses"]] == [
        "GROCERIES",
        "HEALTH",
    ]

    # 5. Empty input rejected
    r_empty = client.post("/api/expenses/parse", json={"raw_text": "   "})
    assert r_empty.status_code == 422


def test_filter_expenses_and_reclassify_with_learned_override(client: TestClient) -> None:
    # Ingest an ambiguous vendor
    r_ingest = client.post(
        "/api/expenses/parse",
        json={"raw_text": "Paid Rs 950 to Kaveri Artisans Studio via UPI on 2026-12-10."},
    )
    assert r_ingest.status_code == 201
    exp_id = r_ingest.json()["expenses"][0]["record"]["id"]

    # Re-classify to SHOPPING -> automatically saves merchant_override
    r_patch = client.patch(
        f"/api/expenses/{exp_id}/category",
        json={"category": "SHOPPING"},
    )
    assert r_patch.status_code == 200
    patched = r_patch.json()
    assert patched["override_saved"] is True
    assert patched["expense"]["category"] == "SHOPPING"
    assert patched["expense"]["classification_source"] == "user_override"
    assert patched["expense"]["confidence"] == 1.0

    # Future transaction from same merchant auto-classifies via user_override
    r_future = client.post(
        "/api/expenses/parse",
        json={"raw_text": "Paid Rs 400 to Kaveri Artisans Studio via UPI on 2026-12-12."},
    )
    assert r_future.status_code == 201
    future_item = r_future.json()["expenses"][0]
    assert future_item["record"]["category"] == "SHOPPING"
    assert future_item["record"]["classification_source"] == "user_override"
    assert future_item["extraction_source"] == "user_override"
    assert future_item["record"]["confidence"] == 1.0

    # Filter endpoints
    r_filtered = client.get("/api/expenses", params={"month": "2026-12", "category": "SHOPPING"})
    assert r_filtered.status_code == 200
    assert len(r_filtered.json()) == 2

    # 404 on unknown expense ID
    r_missing = client.patch("/api/expenses/missing-id/category", json={"category": "OTHER"})
    assert r_missing.status_code == 404


def test_budgets_summary_and_demo_seed(client: TestClient) -> None:
    # Set a budget and add an expense that stays under budget
    r_budget = client.post(
        "/api/budgets",
        json={"category": "FOOD_DINING", "monthly_limit": 2000.0, "currency": "INR"},
    )
    assert r_budget.status_code == 201
    assert r_budget.json()["monthly_limit"] == 2000.0

    client.post(
        "/api/expenses/parse",
        json={"raw_text": "Rs. 500.00 spent at ZOMATO on 2026-12-03 via UPI."},
    )

    r_summary = client.get("/api/summary", params={"month": "2026-12"})
    assert r_summary.status_code == 200
    summary = r_summary.json()
    assert summary["month"] == "2026-12"
    assert summary["total_spent"] == 500.0
    assert summary["expense_count"] == 1
    assert summary["total_budget_limit"] == 2000.0
    assert summary["total_budget_remaining"] == 1500.0
    assert summary["budget_status"]["FOOD_DINING"]["utilization_pct"] == 25.0
    assert summary["classification_sources"]["rule"] == 1

    # Load demo seed data (resetting previous test rows)
    r_seed = client.post(
        "/api/demo/seed",
        json={"reset": True, "month": "2026-12"},
    )
    assert r_seed.status_code == 201
    seed_body = r_seed.json()
    assert seed_body["expenses_created"] >= 10
    assert seed_body["budgets_configured"] >= 5
    assert seed_body["month"] == "2026-12"

    r_anomalies = client.get(
        "/api/expenses",
        params={"month": "2026-12", "anomalies_only": "true"},
    )
    assert r_anomalies.status_code == 200
    assert len(r_anomalies.json()) >= 1

    r_demo_summary = client.get("/api/summary", params={"month": "2026-12"})
    assert r_demo_summary.status_code == 200
    demo_summary = r_demo_summary.json()
    assert demo_summary["expense_count"] == seed_body["expenses_created"]
    assert demo_summary["anomaly_count"] >= 1
    assert demo_summary["total_spent"] > 0
