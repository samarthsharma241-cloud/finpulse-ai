"""Quantitative benchmark harness for FinPulse AI ExpenseExtractor.

Run with:
    python -m evals.eval_extraction
"""

from __future__ import annotations

import datetime as dt
import math
import os
from dataclasses import dataclass

from finpulse.db import normalize_merchant_key
from finpulse.extractor import ExpenseExtractor, ExtractionSource
from finpulse.schemas import Category


@dataclass(frozen=True)
class BenchmarkCase:
    """Single labeled evaluation sample."""

    name: str
    raw_text: str
    expected_merchant: str
    expected_amount: float
    expected_date: dt.date
    expected_payment_mode: str
    expected_category: Category


BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        name="upi_vpa_swiggy",
        raw_text="Rs. 450.00 debited from A/c XX1234 on 11-12-2026 to VPA swiggy@icici (UPI Ref 882190).",
        expected_merchant="Swiggy",
        expected_amount=450.00,
        expected_date=dt.date(2026, 12, 11),
        expected_payment_mode="UPI",
        expected_category=Category.FOOD_DINING,
    ),
    BenchmarkCase(
        name="upi_gpay_blinkit",
        raw_text="INR 1,480.00 spent at Blinkit on 2026-12-02 via Google Pay UPI.",
        expected_merchant="Blinkit",
        expected_amount=1480.00,
        expected_date=dt.date(2026, 12, 2),
        expected_payment_mode="UPI",
        expected_category=Category.GROCERIES,
    ),
    BenchmarkCase(
        name="upi_vpa_uber",
        raw_text="Rs 310 debited on 03-12-2026 to VPA uber.bd@axisbank (UPI Ref 401103).",
        expected_merchant="Uber",
        expected_amount=310.00,
        expected_date=dt.date(2026, 12, 3),
        expected_payment_mode="UPI",
        expected_category=Category.TRANSPORT,
    ),
    BenchmarkCase(
        name="netbanking_netflix",
        raw_text="Your A/c XX4321 debited for Rs.2,499 on 05-Dec-2026 towards NETFLIX.COM via NetBanking.",
        expected_merchant="NETFLIX.COM",
        expected_amount=2499.00,
        expected_date=dt.date(2026, 12, 5),
        expected_payment_mode="NetBanking",
        expected_category=Category.SUBSCRIPTIONS,
    ),
    BenchmarkCase(
        name="card_amazon",
        raw_text="INR 1,299.50 spent on HDFC Bank Card xx4567 at AMAZON IN on 2026-12-10.",
        expected_merchant="AMAZON IN",
        expected_amount=1299.50,
        expected_date=dt.date(2026, 12, 10),
        expected_payment_mode="Card",
        expected_category=Category.SHOPPING,
    ),
    BenchmarkCase(
        name="upi_phonepe_bescom",
        raw_text="Paid Rs. 1,850.00 to BESCOM Bangalore on 05/12/2026 via PhonePe UPI.",
        expected_merchant="BESCOM Bangalore",
        expected_amount=1850.00,
        expected_date=dt.date(2026, 12, 5),
        expected_payment_mode="UPI",
        expected_category=Category.UTILITIES,
    ),
    BenchmarkCase(
        name="card_short_year_zomato",
        raw_text="Debited INR 540 from a/c **9876 via Credit Card xx4567 at ZOMATO on 06/12/26.",
        expected_merchant="ZOMATO",
        expected_amount=540.00,
        expected_date=dt.date(2026, 12, 6),
        expected_payment_mode="Card",
        expected_category=Category.FOOD_DINING,
    ),
    BenchmarkCase(
        name="upi_paytm_airtel",
        raw_text="Paid Rs 799 to Airtel Postpaid via Paytm UPI on 07 Dec 2026.",
        expected_merchant="Airtel Postpaid",
        expected_amount=799.00,
        expected_date=dt.date(2026, 12, 7),
        expected_payment_mode="UPI",
        expected_category=Category.UTILITIES,
    ),
    BenchmarkCase(
        name="upi_bigbasket",
        raw_text="INR 2,650.00 debited from A/c XX1234 at BigBasket on 08-12-2026 via UPI.",
        expected_merchant="BigBasket",
        expected_amount=2650.00,
        expected_date=dt.date(2026, 12, 8),
        expected_payment_mode="UPI",
        expected_category=Category.GROCERIES,
    ),
    BenchmarkCase(
        name="card_starbucks",
        raw_text="Rs. 480.00 spent at Starbucks on 09-12-2026 via Credit Card xx4567.",
        expected_merchant="Starbucks",
        expected_amount=480.00,
        expected_date=dt.date(2026, 12, 9),
        expected_payment_mode="Card",
        expected_category=Category.FOOD_DINING,
    ),
    BenchmarkCase(
        name="upi_apollo",
        raw_text="INR 1,150.00 paid to Apollo Pharmacy on 10-12-2026 via UPI.",
        expected_merchant="Apollo Pharmacy",
        expected_amount=1150.00,
        expected_date=dt.date(2026, 12, 10),
        expected_payment_mode="UPI",
        expected_category=Category.HEALTH,
    ),
    BenchmarkCase(
        name="card_myntra",
        raw_text="Rs. 5,450.00 spent on Debit Card xx4567 at Myntra on 11-12-2026.",
        expected_merchant="Myntra",
        expected_amount=5450.00,
        expected_date=dt.date(2026, 12, 11),
        expected_payment_mode="Card",
        expected_category=Category.SHOPPING,
    ),
    BenchmarkCase(
        name="card_cashback_edge_bookmyshow",
        raw_text="Card swipe INR 2,150.00 at BookMyShow IMAX on 05-Dec-2026 (Cashback Rs 150 pending).",
        expected_merchant="BookMyShow IMAX",
        expected_amount=2150.00,
        expected_date=dt.date(2026, 12, 5),
        expected_payment_mode="Card",
        expected_category=Category.ENTERTAINMENT,
    ),
    BenchmarkCase(
        name="usd_card_openai",
        raw_text="Spent $19.99 at OPENAI *CHATGPT on 2026-12-01 via Credit Card.",
        expected_merchant="OPENAI *CHATGPT",
        expected_amount=19.99,
        expected_date=dt.date(2026, 12, 1),
        expected_payment_mode="Card",
        expected_category=Category.SUBSCRIPTIONS,
    ),
    BenchmarkCase(
        name="netbanking_irctc",
        raw_text="Rs. 3,890.00 debited from A/c XX9910 on 04-12-2026 towards IRCTC Rail via NetBanking.",
        expected_merchant="IRCTC Rail",
        expected_amount=3890.00,
        expected_date=dt.date(2026, 12, 4),
        expected_payment_mode="NetBanking",
        expected_category=Category.TRAVEL,
    ),
    BenchmarkCase(
        name="split_edge_instamart",
        raw_text="Paid Rs 620.00 (split 50% of 1240) to Swiggy Instamart via UPI on 2026-12-07.",
        expected_merchant="Swiggy Instamart",
        expected_amount=620.00,
        expected_date=dt.date(2026, 12, 7),
        expected_payment_mode="UPI",
        expected_category=Category.GROCERIES,
    ),
    BenchmarkCase(
        name="cash_bakery",
        raw_text="Cash payment of Rs 150 to Local Bakery on 2026-12-09.",
        expected_merchant="Local Bakery",
        expected_amount=150.00,
        expected_date=dt.date(2026, 12, 9),
        expected_payment_mode="Cash",
        expected_category=Category.FOOD_DINING,
    ),
    BenchmarkCase(
        name="rupay_fuel_indianoil",
        raw_text="INR 2,200.00 paid to IndianOil Fuel Station on 06-12-2026 via RuPay Card.",
        expected_merchant="IndianOil Fuel Station",
        expected_amount=2200.00,
        expected_date=dt.date(2026, 12, 6),
        expected_payment_mode="Card",
        expected_category=Category.TRANSPORT,
    ),
    BenchmarkCase(
        name="card_amazon_prime_precedence",
        raw_text="Rs. 999.00 debited on 03-12-2026 to Amazon Prime via HDFC Credit Card xx1122.",
        expected_merchant="Amazon Prime",
        expected_amount=999.00,
        expected_date=dt.date(2026, 12, 3),
        expected_payment_mode="Card",
        expected_category=Category.SUBSCRIPTIONS,
    ),
    BenchmarkCase(
        name="netbanking_coursera",
        raw_text="Paid Rs 1,499.00 to Coursera on 2026-12-02 via NetBanking.",
        expected_merchant="Coursera",
        expected_amount=1499.00,
        expected_date=dt.date(2026, 12, 2),
        expected_payment_mode="NetBanking",
        expected_category=Category.EDUCATION,
    ),
    BenchmarkCase(
        name="upi_third_wave",
        raw_text="Rs. 890.00 spent at Third Wave Coffee on 11-12-2026 via Google Pay UPI.",
        expected_merchant="Third Wave Coffee",
        expected_amount=890.00,
        expected_date=dt.date(2026, 12, 11),
        expected_payment_mode="UPI",
        expected_category=Category.FOOD_DINING,
    ),
    BenchmarkCase(
        name="messy_no_currency_prefix_zepto",
        raw_text="  paid   375   at   Zepto   on 2026-12-04 via UPI  ",
        expected_merchant="Zepto",
        expected_amount=375.00,
        expected_date=dt.date(2026, 12, 4),
        expected_payment_mode="UPI",
        expected_category=Category.GROCERIES,
    ),
    BenchmarkCase(
        name="health_keyword_dental",
        raw_text="Paid INR 1,250.00 to Sparkle Dental Care on 2026-12-08 via Card.",
        expected_merchant="Sparkle Dental Care",
        expected_amount=1250.00,
        expected_date=dt.date(2026, 12, 8),
        expected_payment_mode="Card",
        expected_category=Category.HEALTH,
    ),
    BenchmarkCase(
        name="ambiguous_local_crafts",
        raw_text="Rs 920.00 debited to Kaveri Artisans Collective via UPI on 10-12-2026.",
        expected_merchant="Kaveri Artisans Collective",
        expected_amount=920.00,
        expected_date=dt.date(2026, 12, 10),
        expected_payment_mode="UPI",
        expected_category=Category.SHOPPING,
    ),
    BenchmarkCase(
        name="ambiguous_local_decor",
        raw_text="Paid Rs 650 at UrbanCraft Decor via UPI on 2026-12-09.",
        expected_merchant="UrbanCraft Decor",
        expected_amount=650.00,
        expected_date=dt.date(2026, 12, 9),
        expected_payment_mode="UPI",
        expected_category=Category.SHOPPING,
    ),
)


@dataclass
class EvalSummary:
    """Aggregated quantitative metrics across the benchmark dataset."""

    total: int
    merchant_hits: int
    amount_hits: int
    date_hits: int
    payment_mode_hits: int
    category_hits: int
    avg_latency_ms: float
    source_counts: dict[str, int]


def run_evaluation(*, force_offline: bool = True) -> EvalSummary:
    """Execute the 25-sample extraction benchmark and return summary metrics."""
    extractor = ExpenseExtractor(api_key="" if force_offline else os.getenv("LLM_API_KEY"))

    merchant_hits = 0
    amount_hits = 0
    date_hits = 0
    mode_hits = 0
    category_hits = 0
    latencies: list[float] = []
    source_counts: dict[str, int] = {src.value: 0 for src in ExtractionSource}

    for case in BENCHMARK_CASES:
        res = extractor.extract(case.raw_text)
        exp = res.expense
        latencies.append(res.latency_ms)
        source_counts[res.source.value] = source_counts.get(res.source.value, 0) + 1

        if normalize_merchant_key(exp.merchant) == normalize_merchant_key(case.expected_merchant):
            merchant_hits += 1
        if math.isclose(exp.amount, case.expected_amount, rel_tol=0.0, abs_tol=0.01):
            amount_hits += 1
        if exp.date == case.expected_date:
            date_hits += 1
        if exp.payment_mode.lower() == case.expected_payment_mode.lower():
            mode_hits += 1
        if exp.category == case.expected_category:
            category_hits += 1

    total = len(BENCHMARK_CASES)
    avg_latency = round(sum(latencies) / total, 3) if total else 0.0
    return EvalSummary(
        total=total,
        merchant_hits=merchant_hits,
        amount_hits=amount_hits,
        date_hits=date_hits,
        payment_mode_hits=mode_hits,
        category_hits=category_hits,
        avg_latency_ms=avg_latency,
        source_counts=source_counts,
    )


def format_markdown_report(summary: EvalSummary) -> str:
    """Render evaluation metrics as clean Markdown tables."""
    def pct(hits: int) -> str:
        return f"{(hits / summary.total) * 100:.1f}%" if summary.total else "0.0%"

    lines = [
        f"## FinPulse AI Extraction Benchmark ({summary.total} Samples)",
        "",
        "| Metric | Score | Accuracy / Value |",
        "| --- | --- | --- |",
        f"| Merchant Extraction | {summary.merchant_hits}/{summary.total} | {pct(summary.merchant_hits)} |",
        f"| Amount Extraction | {summary.amount_hits}/{summary.total} | {pct(summary.amount_hits)} |",
        f"| Date Extraction | {summary.date_hits}/{summary.total} | {pct(summary.date_hits)} |",
        f"| Payment Mode Extraction | {summary.payment_mode_hits}/{summary.total} | {pct(summary.payment_mode_hits)} |",
        f"| Category Classification | {summary.category_hits}/{summary.total} | {pct(summary.category_hits)} |",
        f"| Average Extraction Latency | — | {summary.avg_latency_ms:.3f} ms |",
        "",
        "### Fallback Distribution",
        "",
        "| Extraction Source | Count | Share |",
        "| --- | --- | --- |",
    ]
    for source, count in summary.source_counts.items():
        lines.append(f"| `{source}` | {count} | {pct(count)} |")

    return "\n".join(lines)


def main() -> None:
    summary = run_evaluation(force_offline=True)
    print(format_markdown_report(summary))


if __name__ == "__main__":
    main()
