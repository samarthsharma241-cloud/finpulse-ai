"""Unit tests for FinPulse AI schemas, SQLite storage, and deterministic rule engine."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
from pydantic import ValidationError

from finpulse.db import ExpenseDB, normalize_merchant_key
from finpulse.rules import (
    build_expense_from_raw,
    classify_expense,
    parse_csv_row,
    parse_raw_alert,
)
from finpulse.schemas import (
    BudgetLimit,
    Category,
    ClassificationSource,
    ExpenseCreate,
    ExpenseRecord,
    MonthlySummary,
)


# ---------------------------------------------------------------------------
# Schema validation tests
# ---------------------------------------------------------------------------


def test_category_enum_contains_all_expected_values() -> None:
    expected = {
        "FOOD_DINING",
        "GROCERIES",
        "TRANSPORT",
        "SHOPPING",
        "UTILITIES",
        "SUBSCRIPTIONS",
        "HEALTH",
        "TRAVEL",
        "ENTERTAINMENT",
        "EDUCATION",
        "OTHER",
    }
    assert {c.value for c in Category} == expected


def test_expense_create_and_record_validation() -> None:
    expense = ExpenseCreate(
        merchant="  Swiggy  ",
        amount=450.5,
        currency="inr",
        category=Category.FOOD_DINING,
        date="2026-12-10",  # type: ignore[arg-type]
        payment_mode="UPI",
        raw_text="Paid Rs. 450.50 to Swiggy",
        classification_source=ClassificationSource.RULE,
        confidence=0.96,
    )
    assert expense.merchant == "Swiggy"
    assert expense.currency == "INR"
    assert expense.date == dt.date(2026, 12, 10)
    assert expense.is_anomaly is False
    assert expense.anomaly_reason is None

    record = ExpenseRecord(id="exp-001", **expense.model_dump())
    assert record.id == "exp-001"

    with pytest.raises(ValidationError):
        ExpenseCreate(merchant="Swiggy", amount=0, date=dt.date(2026, 12, 10))

    with pytest.raises(ValidationError):
        ExpenseCreate(merchant="Swiggy", amount=-25.0, date=dt.date(2026, 12, 10))

    with pytest.raises(ValidationError):
        ExpenseCreate(merchant="   ", amount=100.0, date=dt.date(2026, 12, 10))

    with pytest.raises(ValidationError):
        ExpenseCreate(
            merchant="Swiggy",
            amount=100.0,
            date=dt.date(2026, 12, 10),
            confidence=1.2,
        )


def test_budget_and_monthly_summary_validation() -> None:
    budget = BudgetLimit(category=Category.FOOD_DINING, monthly_limit=5000.0, currency="inr")
    assert budget.currency == "INR"

    with pytest.raises(ValidationError):
        BudgetLimit(category=Category.FOOD_DINING, monthly_limit=-10.0)

    summary = MonthlySummary(month="2026-12", total_spent=1200.0, expense_count=3)
    assert summary.month == "2026-12"

    with pytest.raises(ValidationError):
        MonthlySummary(month="2026-13-01")


# ---------------------------------------------------------------------------
# SQLite storage tests
# ---------------------------------------------------------------------------


@pytest.fixture()
def db(tmp_path: Path) -> ExpenseDB:
    return ExpenseDB(tmp_path / "finpulse_test.db")


def test_expense_crud_and_filtering(db: ExpenseDB) -> None:
    e1 = db.create_expense(
        ExpenseCreate(
            merchant="Swiggy",
            amount=420.0,
            category=Category.FOOD_DINING,
            date=dt.date(2026, 12, 1),
            payment_mode="UPI",
            confidence=0.96,
        )
    )
    e2 = db.create_expense(
        ExpenseCreate(
            merchant="Uber India",
            amount=280.0,
            category=Category.TRANSPORT,
            date=dt.date(2026, 12, 5),
            payment_mode="Card",
            confidence=0.95,
            is_anomaly=True,
            anomaly_reason="Late-night surge",
        )
    )
    db.create_expense(
        ExpenseCreate(
            merchant="BigBasket",
            amount=1800.0,
            category=Category.GROCERIES,
            date=dt.date(2026, 11, 20),
            payment_mode="UPI",
            confidence=0.96,
        )
    )

    fetched = db.get_expense(e1.id)
    assert fetched is not None
    assert fetched.merchant == "Swiggy"
    assert fetched.amount == 420.0

    dec_expenses = db.list_expenses(month="2026-12")
    assert [e.id for e in dec_expenses] == [e2.id, e1.id]

    anomalies = db.list_expenses(anomalies_only=True)
    assert [e.id for e in anomalies] == [e2.id]
    assert anomalies[0].anomaly_reason == "Late-night surge"

    food_only = db.list_expenses(category=Category.FOOD_DINING)
    assert len(food_only) == 1

    updated = db.update_expense(
        e1.id,
        category=Category.GROCERIES,
        classification_source=ClassificationSource.USER_OVERRIDE,
        confidence=1.0,
    )
    assert updated is not None
    assert updated.category == Category.GROCERIES
    assert updated.classification_source == ClassificationSource.USER_OVERRIDE

    with pytest.raises(ValueError, match="Unsupported update field"):
        db.update_expense(e1.id, id="new-id")

    assert db.delete_expense(e1.id) is True
    assert db.get_expense(e1.id) is None
    assert db.delete_expense("non-existent") is False


def test_budgets_and_monthly_summary(db: ExpenseDB) -> None:
    db.set_budget(BudgetLimit(category=Category.FOOD_DINING, monthly_limit=1000.0))
    db.set_budget(BudgetLimit(category=Category.TRANSPORT, monthly_limit=500.0))
    # Upsert existing budget
    db.set_budget(BudgetLimit(category=Category.FOOD_DINING, monthly_limit=1200.0))

    food_budget = db.get_budget(Category.FOOD_DINING)
    assert food_budget is not None
    assert food_budget.monthly_limit == 1200.0
    assert len(db.list_budgets()) == 2

    db.create_expense(
        ExpenseCreate(
            merchant="Zomato",
            amount=800.0,
            category=Category.FOOD_DINING,
            date=dt.date(2026, 12, 2),
        )
    )
    db.create_expense(
        ExpenseCreate(
            merchant="Starbucks",
            amount=600.0,
            category=Category.FOOD_DINING,
            date=dt.date(2026, 12, 8),
            is_anomaly=True,
            anomaly_reason="2x usual cafe spend",
        )
    )
    db.create_expense(
        ExpenseCreate(
            merchant="Uber",
            amount=300.0,
            category=Category.TRANSPORT,
            date=dt.date(2026, 12, 9),
        )
    )
    # Different month should be excluded
    db.create_expense(
        ExpenseCreate(
            merchant="Zomato",
            amount=5000.0,
            category=Category.FOOD_DINING,
            date=dt.date(2026, 11, 29),
        )
    )

    totals = db.get_monthly_category_totals("2026-12")
    assert totals == {
        Category.FOOD_DINING: 1400.0,
        Category.TRANSPORT: 300.0,
    }

    summary = db.get_monthly_summary("2026-12")
    assert summary.total_spent == 1700.0
    assert summary.expense_count == 3
    assert summary.anomaly_count == 1
    assert summary.budget_status[Category.FOOD_DINING].is_over_budget is True
    assert summary.budget_status[Category.FOOD_DINING].remaining == -200.0
    assert summary.budget_status[Category.TRANSPORT].is_over_budget is False
    assert summary.budget_status[Category.TRANSPORT].utilization_pct == 60.0

    assert db.delete_budget(Category.TRANSPORT) is True
    assert db.get_budget(Category.TRANSPORT) is None


def test_merchant_overrides_persistence_and_memory_db() -> None:
    mem_db = ExpenseDB(":memory:")
    try:
        mem_db.save_merchant_override("  Blue   Tokai Coffee  ", Category.SUBSCRIPTIONS)
        assert normalize_merchant_key("  Blue   Tokai Coffee ") == "blue tokai coffee"
        assert mem_db.get_merchant_override("blue tokai coffee") == Category.SUBSCRIPTIONS
        assert mem_db.list_merchant_overrides() == {
            "blue tokai coffee": Category.SUBSCRIPTIONS
        }
        assert mem_db.delete_merchant_override("BLUE TOKAI COFFEE") is True
        assert mem_db.get_merchant_override("blue tokai coffee") is None
    finally:
        mem_db.close()


# ---------------------------------------------------------------------------
# Deterministic rule engine & extraction tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("merchant", "expected_category"),
    [
        ("Swiggy", Category.FOOD_DINING),
        ("Swiggy Instamart", Category.GROCERIES),
        ("Blinkit", Category.GROCERIES),
        ("Uber India", Category.TRANSPORT),
        ("IndianOil Fuel Station", Category.TRANSPORT),
        ("Amazon", Category.SHOPPING),
        ("Amazon Prime", Category.SUBSCRIPTIONS),
        ("BESCOM Bangalore", Category.UTILITIES),
        ("Airtel Postpaid", Category.UTILITIES),
        ("Netflix", Category.SUBSCRIPTIONS),
        ("Apollo Pharmacy", Category.HEALTH),
        ("IRCTC Rail", Category.TRAVEL),
        ("BookMyShow", Category.ENTERTAINMENT),
        ("Coursera", Category.EDUCATION),
    ],
)
def test_classify_expense_curated_rules(merchant: str, expected_category: Category) -> None:
    result = classify_expense(merchant)
    assert result.category == expected_category
    assert result.confidence >= 0.80
    assert result.source == ClassificationSource.RULE


def test_classify_expense_prefers_merchant_override(db: ExpenseDB) -> None:
    # Override Amazon to GROCERIES via DB
    db.save_merchant_override("Amazon", Category.GROCERIES)
    result = classify_expense("  amazon ", db=db)
    assert result.category == Category.GROCERIES
    assert result.confidence == 1.0
    assert result.source == ClassificationSource.USER_OVERRIDE
    assert result.matched_rule == "merchant_override"

    # Explicit overrides dict also works without DB
    dict_result = classify_expense(
        "My Local Store",
        overrides={"my local store": Category.HEALTH},
    )
    assert dict_result.category == Category.HEALTH
    assert dict_result.confidence == 1.0
    assert dict_result.source == ClassificationSource.USER_OVERRIDE


def test_classify_expense_raw_text_and_unknown_fallback() -> None:
    via_raw = classify_expense(
        "UPI Payment",
        raw_text="Paid Rs 649 to NETFLIX.COM via NetBanking",
    )
    assert via_raw.category == Category.SUBSCRIPTIONS
    assert via_raw.confidence >= 0.80
    assert via_raw.matched_rule is not None and via_raw.matched_rule.endswith(":raw_text")

    unknown = classify_expense("Random Corner Kiosk 99")
    assert unknown.category == Category.OTHER
    assert unknown.confidence < 0.5
    assert unknown.source == ClassificationSource.RULE


def test_parse_raw_alert_variants() -> None:
    sms_upi = "Rs. 450.00 debited from A/c XX1234 on 11-12-2026 to VPA swiggy@icici (UPI Ref No 123456)."
    parsed_upi = parse_raw_alert(sms_upi)
    assert parsed_upi.amount == 450.0
    assert parsed_upi.currency == "INR"
    assert parsed_upi.date == dt.date(2026, 12, 11)
    assert parsed_upi.payment_mode == "UPI"
    assert parsed_upi.merchant == "Swiggy"

    sms_card = "INR 1,299.50 spent on HDFC Bank Card xx4567 at AMAZON IN on 2026-12-10."
    parsed_card = parse_raw_alert(sms_card)
    assert parsed_card.amount == 1299.5
    assert parsed_card.currency == "INR"
    assert parsed_card.date == dt.date(2026, 12, 10)
    assert parsed_card.payment_mode == "Card"
    assert parsed_card.merchant == "AMAZON IN"

    sms_netbanking = "Your A/c XX4321 debited for Rs.2,499 on 05-Dec-2026 towards NETFLIX.COM via NetBanking."
    parsed_nb = parse_raw_alert(sms_netbanking)
    assert parsed_nb.amount == 2499.0
    assert parsed_nb.date == dt.date(2026, 12, 5)
    assert parsed_nb.payment_mode == "NetBanking"
    assert parsed_nb.merchant == "NETFLIX.COM"

    sms_usd = "Spent $19.99 at OPENAI *CHATGPT on 2026-12-01 via Credit Card."
    parsed_usd = parse_raw_alert(sms_usd)
    assert parsed_usd.amount == 19.99
    assert parsed_usd.currency == "USD"
    assert parsed_usd.payment_mode == "Card"
    assert parsed_usd.merchant == "OPENAI *CHATGPT"


def test_parse_csv_row_string_and_dict() -> None:
    row_str = "2026-12-10,Uber India,280.50,Card,INR"
    parsed_str = parse_csv_row(row_str)
    assert parsed_str.date == dt.date(2026, 12, 10)
    assert parsed_str.merchant == "Uber India"
    assert parsed_str.amount == 280.5
    assert parsed_str.payment_mode == "Card"
    assert parsed_str.currency == "INR"

    row_dict = {
        "txn_date": "09/12/2026",
        "description": "BigBasket Grocery",
        "debit": "1,450.00",
        "mode": "Google Pay UPI",
    }
    parsed_dict = parse_csv_row(row_dict)
    assert parsed_dict.date == dt.date(2026, 12, 9)
    assert parsed_dict.merchant == "BigBasket Grocery"
    assert parsed_dict.amount == 1450.0
    assert parsed_dict.payment_mode == "UPI"
    assert parsed_dict.currency == "INR"


def test_build_expense_from_raw_end_to_end(db: ExpenseDB) -> None:
    sms = "Debited INR 649 from a/c **9876 via UPI to ZOMATO on 10/12/26. Ref 998877."
    expense = build_expense_from_raw(sms, db=db)
    assert expense.merchant == "ZOMATO"
    assert expense.amount == 649.0
    assert expense.date == dt.date(2026, 12, 10)
    assert expense.payment_mode == "UPI"
    assert expense.category == Category.FOOD_DINING
    assert expense.classification_source == ClassificationSource.RULE
    assert expense.confidence >= 0.9

    # Persist override and re-run extraction to confirm override takes precedence
    db.save_merchant_override("ZOMATO", Category.ENTERTAINMENT)
    overridden = build_expense_from_raw(sms, db=db)
    assert overridden.category == Category.ENTERTAINMENT
    assert overridden.classification_source == ClassificationSource.USER_OVERRIDE
    assert overridden.confidence == 1.0

    # Persist into DB and verify round-trip
    saved = db.create_expense(overridden)
    assert db.get_expense(saved.id) == saved

    with pytest.raises(ValueError, match="positive amount"):
        build_expense_from_raw("No amount present in this string")
