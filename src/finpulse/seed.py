"""Demo data seeding for FinPulse AI (callable via CLI `--demo` or REST API)."""

from __future__ import annotations

import argparse
import datetime as dt
import os
from dataclasses import dataclass
from pathlib import Path

from finpulse.anomalies import AnomalyDetector
from finpulse.db import ExpenseDB
from finpulse.extractor import ExpenseExtractor
from finpulse.schemas import BudgetLimit, Category


@dataclass(frozen=True)
class SeedResult:
    """Summary of seeded demo records."""

    expenses_created: int
    budgets_configured: int
    month: str


def _demo_budgets() -> list[BudgetLimit]:
    return [
        BudgetLimit(category=Category.FOOD_DINING, monthly_limit=5000.0),
        BudgetLimit(category=Category.GROCERIES, monthly_limit=8000.0),
        BudgetLimit(category=Category.TRANSPORT, monthly_limit=3500.0),
        BudgetLimit(category=Category.SUBSCRIPTIONS, monthly_limit=3000.0),
        BudgetLimit(category=Category.UTILITIES, monthly_limit=4500.0),
        BudgetLimit(category=Category.SHOPPING, monthly_limit=6000.0),
        BudgetLimit(category=Category.HEALTH, monthly_limit=3000.0),
        BudgetLimit(category=Category.ENTERTAINMENT, monthly_limit=2000.0),
    ]


def _demo_raw_transactions(ref_date: dt.date) -> list[str]:
    """Generate realistic sample bank/UPI alerts anchored in ref_date's month."""
    y, m = ref_date.year, ref_date.month

    def d(day: int) -> str:
        clamped = min(day, 28)
        return f"{clamped:02d}-{m:02d}-{y}"

    return [
        f"Rs. 420.00 debited from A/c XX1234 on {d(1)} to VPA swiggy@icici (UPI Ref 401101).",
        f"INR 1,480.00 spent at Blinkit on {d(2)} via Google Pay UPI.",
        f"Rs. 310.00 debited on {d(3)} to Uber India via UPI Ref 401103.",
        f"Your A/c XX4321 debited for Rs. 649.00 on {d(4)} towards NETFLIX.COM via NetBanking.",
        f"Paid INR 1,850.00 to BESCOM Bangalore on {d(5)} via UPI.",
        f"Rs. 540.00 spent at ZOMATO on {d(6)} via HDFC Card xx4567.",
        f"Paid Rs. 799.00 to Airtel Postpaid on {d(7)} via PhonePe UPI.",
        f"INR 2,650.00 debited from A/c XX1234 on {d(8)} at BigBasket via UPI.",
        f"Rs. 480.00 spent at Starbucks on {d(9)} via Credit Card xx4567.",
        f"INR 1,150.00 paid to Apollo Pharmacy on {d(10)} via UPI.",
        f"Rs. 5,450.00 spent on Card xx4567 at Myntra on {d(11)}.",
        f"Paid Rs. 650.00 to BookMyShow on {d(12)} via UPI.",
        # Intentional duplicate within 24h & spike to showcase anomaly detection:
        f"Rs. 480.00 spent at Starbucks on {d(9)} via Credit Card xx4567.",
        f"INR 3,400.00 debited at Taj Hotels Dining on {d(11)} via Credit Card xx4567.",
        # Ambiguous merchant to showcase low-confidence / re-classification workflow:
        f"Paid Rs. 920.00 to Kaveri Artisans Collective on {d(10)} via UPI.",
    ]


def seed_demo_data(
    db: ExpenseDB,
    *,
    extractor: ExpenseExtractor | None = None,
    detector: AnomalyDetector | None = None,
    reference_date: dt.date | None = None,
    reset: bool = False,
) -> SeedResult:
    """Populate realistic sample budgets and transactions into ExpenseDB."""
    ref_date = reference_date or dt.date.today()
    month_str = ref_date.strftime("%Y-%m")

    if reset:
        with db.connection() as conn:
            conn.execute("DELETE FROM expenses")
            conn.execute("DELETE FROM budgets")
            conn.execute("DELETE FROM merchant_overrides")

    budgets = _demo_budgets()
    for budget in budgets:
        db.set_budget(budget)

    ext = extractor or ExpenseExtractor(db=db)
    det = detector or AnomalyDetector(db=db)

    created_count = 0
    for raw_line in _demo_raw_transactions(ref_date):
        result = ext.extract(raw_line, default_date=ref_date)
        annotated, _report = det.inspect_and_annotate(result.expense)
        db.create_expense(annotated)
        created_count += 1

    return SeedResult(
        expenses_created=created_count,
        budgets_configured=len(budgets),
        month=month_str,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed FinPulse AI with demo data.")
    parser.add_argument("--demo", action="store_true", help="Load sample transactions and budgets.")
    parser.add_argument("--reset", action="store_true", help="Clear existing data before seeding.")
    parser.add_argument(
        "--db-path",
        default=os.getenv("DB_PATH", "finpulse.db"),
        help="Path to SQLite database file.",
    )
    args = parser.parse_args()

    if not args.demo:
        parser.print_help()
        return

    db = ExpenseDB(Path(args.db_path))
    result = seed_demo_data(db, reset=args.reset)
    print(
        f"Seeded {result.expenses_created} expenses and {result.budgets_configured} budgets "
        f"for {result.month} into {db.db_path}."
    )


if __name__ == "__main__":
    main()
