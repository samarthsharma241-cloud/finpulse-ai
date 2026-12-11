"""Unit tests for Phase 2: ExpenseExtractor (rules, LLM fallback, heuristics) and AnomalyDetector."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import httpx
import pytest

from finpulse.anomalies import AnomalyDetector
from finpulse.db import ExpenseDB
from finpulse.extractor import ExpenseExtractor, ExtractionSource
from finpulse.schemas import (
    BudgetLimit,
    Category,
    ClassificationSource,
    ExpenseCreate,
)


@pytest.fixture()
def db(tmp_path: Path) -> ExpenseDB:
    return ExpenseDB(tmp_path / "phase2_test.db")


def _chat_completion_response(payload: dict | str, status_code: int = 200) -> httpx.Response:
    content = payload if isinstance(payload, str) else json.dumps(payload)
    return httpx.Response(
        status_code=status_code,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        },
    )


# ---------------------------------------------------------------------------
# ExpenseExtractor tests
# ---------------------------------------------------------------------------


def test_extractor_deterministic_rule_and_override_paths(
    db: ExpenseDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    extractor = ExpenseExtractor(db=db)

    res = extractor.extract(
        "Rs. 450.00 debited from A/c XX1234 on 11-12-2026 to VPA swiggy@icici (UPI Ref 9911)."
    )
    assert res.source == ExtractionSource.RULE
    assert res.used_llm is False
    assert res.latency_ms >= 0.0
    assert res.expense.merchant == "Swiggy"
    assert res.expense.amount == 450.0
    assert res.expense.category == Category.FOOD_DINING
    assert res.expense.classification_source == ClassificationSource.RULE

    db.save_merchant_override("Swiggy", Category.ENTERTAINMENT)
    overridden = extractor.extract(
        "Rs. 450.00 debited from A/c XX1234 on 11-12-2026 to VPA swiggy@icici."
    )
    assert overridden.source == ExtractionSource.USER_OVERRIDE
    assert overridden.used_llm is False
    assert overridden.expense.category == Category.ENTERTAINMENT
    assert overridden.expense.classification_source == ClassificationSource.USER_OVERRIDE
    assert overridden.expense.confidence == 1.0


def test_extractor_offline_heuristic_fallback_without_api_key(
    db: ExpenseDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    extractor = ExpenseExtractor(db=db)

    # Ambiguous merchant (confidence < 0.75) and bare numeric amount without currency prefix
    res = extractor.extract(
        "Paid 375 for snacks at Mohan Corner Store on 2026-12-10",
    )
    assert res.source == ExtractionSource.HEURISTIC_FALLBACK
    assert res.used_llm is False
    assert res.llm_error is None
    assert res.latency_ms >= 0.0
    assert res.expense.amount == 375.0
    assert res.expense.date == dt.date(2026, 12, 10)
    assert res.expense.merchant != ""
    assert res.expense.classification_source == ClassificationSource.RULE


def test_extractor_mocked_llm_json_schema_fallback(
    db: ExpenseDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key-123")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["Authorization"] == "Bearer test-key-123"
        captured_requests.append(json.loads(request.content.decode("utf-8")))
        return _chat_completion_response(
            {
                "merchant": "Cult Health Studio",
                "amount": 1999.0,
                "currency": "INR",
                "category": "HEALTH",
                "date": "2026-12-09",
                "payment_mode": "UPI",
                "confidence": 0.91,
            }
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    extractor = ExpenseExtractor(db=db, http_client=client)

    res = extractor.extract(
        "Alert: INR 1,999.00 debited to VPA studio99@ybl on 09-12-2026"
    )
    assert len(captured_requests) == 1
    assert captured_requests[0]["response_format"]["type"] == "json_schema"
    assert res.source == ExtractionSource.AI_FALLBACK
    assert res.used_llm is True
    assert res.llm_error is None
    assert res.expense.merchant == "Cult Health Studio"
    assert res.expense.amount == 1999.0
    assert res.expense.category == Category.HEALTH
    assert res.expense.date == dt.date(2026, 12, 9)
    assert res.expense.payment_mode == "UPI"
    assert res.expense.classification_source == ClassificationSource.AI_FALLBACK
    assert res.expense.confidence == 0.91


def test_extractor_retries_malformed_llm_then_succeeds(
    db: ExpenseDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key-123")
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _chat_completion_response("{not valid json")
        return _chat_completion_response(
            {
                "merchant": "Namma Metro SmartCard",
                "amount": 500.0,
                "currency": "INR",
                "category": "TRANSPORT",
                "date": "2026-12-10",
                "payment_mode": "Card",
                "confidence": 0.89,
            }
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    extractor = ExpenseExtractor(db=db, http_client=client, max_retries=1)

    res = extractor.extract("Rs 500 spent at MetroLink SmartCard Topup on 10-12-2026")
    assert attempts == 2
    assert res.source == ExtractionSource.AI_FALLBACK
    assert res.used_llm is True
    assert res.expense.category == Category.TRANSPORT


def test_extractor_recovers_to_heuristics_when_llm_fails_or_malformed(
    db: ExpenseDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key-123")

    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        # Invalid schema: negative amount
        return _chat_completion_response(
            {
                "merchant": "Unknown Vendor",
                "amount": -100,
                "currency": "INR",
                "category": "OTHER",
                "date": "2026-12-10",
                "payment_mode": "UPI",
                "confidence": 0.5,
            }
        )

    bad_client = httpx.Client(transport=httpx.MockTransport(bad_json_handler))
    extractor = ExpenseExtractor(db=db, http_client=bad_client, max_retries=1)

    res = extractor.extract("Rs. 850.00 debited to Local Vendor XYZ on 2026-12-10 via UPI")
    assert res.source == ExtractionSource.HEURISTIC_FALLBACK
    assert res.used_llm is False
    assert res.llm_error is not None
    assert res.expense.amount == 850.0
    assert res.expense.merchant == "Local Vendor XYZ"
    assert res.expense.payment_mode == "UPI"

    def network_error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Network unreachable", request=request)

    err_client = httpx.Client(transport=httpx.MockTransport(network_error_handler))
    offline_extractor = ExpenseExtractor(db=db, http_client=err_client, max_retries=1)
    offline_res = offline_extractor.extract("Paid INR 620 at Neighborhood Mart on 2026-12-11")
    assert offline_res.source == ExtractionSource.HEURISTIC_FALLBACK
    assert offline_res.used_llm is False
    assert offline_res.llm_error is not None and "ConnectError" in offline_res.llm_error
    assert offline_res.expense.amount == 620.0


# ---------------------------------------------------------------------------
# AnomalyDetector tests
# ---------------------------------------------------------------------------


def test_anomaly_detector_duplicate_detection(db: ExpenseDB) -> None:
    detector = AnomalyDetector(db)

    base = ExpenseCreate(
        merchant="Swiggy",
        amount=450.0,
        category=Category.FOOD_DINING,
        date=dt.date(2026, 12, 10),
        payment_mode="UPI",
    )
    db.create_expense(base)

    # Identical (merchant, amount) on same date (case/whitespace variation) -> flagged
    same_day_dup = ExpenseCreate(
        merchant="  swiggy ",
        amount=450.0,
        category=Category.FOOD_DINING,
        date=dt.date(2026, 12, 10),
        payment_mode="UPI",
    )
    annotated_dup, report_dup = detector.inspect_and_annotate(same_day_dup)
    assert report_dup.is_duplicate is True
    assert report_dup.is_anomaly is True
    assert annotated_dup.is_anomaly is True
    assert annotated_dup.anomaly_reason is not None and "duplicate" in annotated_dup.anomaly_reason.lower()

    # Within 24h (next day) -> flagged
    next_day_dup = ExpenseCreate(
        merchant="Swiggy",
        amount=450.0,
        category=Category.FOOD_DINING,
        date=dt.date(2026, 12, 11),
    )
    assert detector.check(next_day_dup).is_duplicate is True

    # 2 days later (48h) -> NOT duplicate
    later_expense = ExpenseCreate(
        merchant="Swiggy",
        amount=450.0,
        category=Category.FOOD_DINING,
        date=dt.date(2026, 12, 12),
    )
    assert detector.check(later_expense).is_duplicate is False

    # Different amount same day -> NOT duplicate
    diff_amount = ExpenseCreate(
        merchant="Swiggy",
        amount=455.0,
        category=Category.FOOD_DINING,
        date=dt.date(2026, 12, 10),
    )
    assert detector.check(diff_amount).is_duplicate is False


def test_anomaly_detector_category_spike_detection(db: ExpenseDB) -> None:
    detector = AnomalyDetector(db)

    # Only 2 prior transactions -> spike detection should NOT trigger yet
    for day, amt in [(1, 400.0), (2, 400.0)]:
        db.create_expense(
            ExpenseCreate(
                merchant=f"Cafe {day}",
                amount=amt,
                category=Category.FOOD_DINING,
                date=dt.date(2026, 12, day),
            )
        )

    early_high = ExpenseCreate(
        merchant="Fine Dining",
        amount=2000.0,
        category=Category.FOOD_DINING,
        date=dt.date(2026, 12, 3),
    )
    assert detector.check(early_high).is_category_spike is False

    # Add 3rd prior transaction (average = 400.0; 2.5x = 1000.0)
    db.create_expense(
        ExpenseCreate(
            merchant="Cafe 3",
            amount=400.0,
            category=Category.FOOD_DINING,
            date=dt.date(2026, 12, 4),
        )
    )

    at_threshold = ExpenseCreate(
        merchant="Bistro",
        amount=1000.0,
        category=Category.FOOD_DINING,
        date=dt.date(2026, 12, 5),
    )
    assert detector.check(at_threshold).is_category_spike is False

    above_threshold = ExpenseCreate(
        merchant="Luxury Dinner",
        amount=1200.0,
        category=Category.FOOD_DINING,
        date=dt.date(2026, 12, 6),
    )
    spike_annotated, spike_report = detector.inspect_and_annotate(above_threshold)
    assert spike_report.is_category_spike is True
    assert spike_report.is_anomaly is True
    assert spike_report.category_rolling_average == 400.0
    assert spike_annotated.is_anomaly is True
    assert spike_annotated.anomaly_reason is not None and "spike" in spike_annotated.anomaly_reason.lower()


def test_anomaly_detector_budget_thresholds(db: ExpenseDB) -> None:
    detector = AnomalyDetector(db)
    db.set_budget(BudgetLimit(category=Category.SHOPPING, monthly_limit=1000.0))

    db.create_expense(
        ExpenseCreate(
            merchant="Myntra",
            amount=700.0,
            category=Category.SHOPPING,
            date=dt.date(2026, 12, 1),
        )
    )

    # 700 + 150 = 850 (85%) -> below 90% threshold
    ok_exp = ExpenseCreate(
        merchant="Decathlon",
        amount=150.0,
        category=Category.SHOPPING,
        date=dt.date(2026, 12, 5),
    )
    ok_report = detector.check(ok_exp)
    assert ok_report.budget_alert_level == "none"
    assert ok_report.is_anomaly is False

    # 700 + 220 = 920 (92%) -> warning_90
    warn_exp = ExpenseCreate(
        merchant="Ajio",
        amount=220.0,
        category=Category.SHOPPING,
        date=dt.date(2026, 12, 6),
    )
    warn_report = detector.check(warn_exp)
    assert warn_report.budget_alert_level == "warning_90"
    assert warn_report.is_anomaly is True
    assert warn_report.budget_utilization_pct == 92.0

    # 700 + 350 = 1050 (105%) -> exceeded_100
    over_exp = ExpenseCreate(
        merchant="Croma",
        amount=350.0,
        category=Category.SHOPPING,
        date=dt.date(2026, 12, 7),
    )
    annotated_over, over_report = detector.inspect_and_annotate(over_exp)
    assert over_report.budget_alert_level == "exceeded_100"
    assert over_report.is_anomaly is True
    assert over_report.projected_monthly_spend == 1050.0
    assert annotated_over.is_anomaly is True
    assert annotated_over.anomaly_reason is not None and "100%+" in annotated_over.anomaly_reason
