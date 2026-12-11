"""Spend anomaly detection: duplicates, category spikes, and monthly budget thresholds."""

from __future__ import annotations

import datetime as dt
import math
from typing import Literal

from pydantic import BaseModel, Field

from finpulse.db import ExpenseDB, normalize_merchant_key
from finpulse.schemas import ExpenseCreate


class AnomalyReport(BaseModel):
    """Detailed outcome of inspecting an incoming expense prior to persistence."""

    is_anomaly: bool = False
    is_duplicate: bool = False
    is_category_spike: bool = False
    budget_alert_level: Literal["none", "warning_90", "exceeded_100"] = "none"
    reasons: list[str] = Field(default_factory=list)
    anomaly_reason: str | None = None
    category_rolling_average: float | None = None
    projected_monthly_spend: float | None = None
    budget_utilization_pct: float | None = None


class AnomalyDetector:
    """Inspects incoming expenses for duplicates, spend spikes, and budget breaches."""

    def __init__(
        self,
        db: ExpenseDB,
        *,
        duplicate_window_hours: int = 24,
        spike_multiplier: float = 2.5,
        min_category_history: int = 3,
        rolling_window_size: int = 30,
        budget_warning_ratio: float = 0.90,
        budget_exceeded_ratio: float = 1.00,
    ) -> None:
        self.db = db
        self.duplicate_window_hours = duplicate_window_hours
        self.spike_multiplier = spike_multiplier
        self.min_category_history = min_category_history
        self.rolling_window_size = rolling_window_size
        self.budget_warning_ratio = budget_warning_ratio
        self.budget_exceeded_ratio = budget_exceeded_ratio

    def _check_duplicate(self, expense: ExpenseCreate) -> str | None:
        day_radius = max(1, math.ceil(self.duplicate_window_hours / 24))
        candidates = self.db.list_expenses(
            start_date=expense.date - dt.timedelta(days=day_radius),
            end_date=expense.date + dt.timedelta(days=day_radius),
            limit=500,
        )
        incoming_key = normalize_merchant_key(expense.merchant)

        for existing in candidates:
            day_diff = abs((expense.date - existing.date).days)
            if day_diff * 24 > self.duplicate_window_hours:
                continue
            if (
                normalize_merchant_key(existing.merchant) == incoming_key
                and existing.currency == expense.currency
                and math.isclose(existing.amount, expense.amount, rel_tol=0.0, abs_tol=1e-6)
            ):
                return (
                    f"Possible duplicate: identical {expense.merchant} charge of "
                    f"{expense.amount:.2f} {expense.currency} recorded on {existing.date.isoformat()} "
                    f"(id={existing.id})"
                )
        return None

    def _check_category_spike(self, expense: ExpenseCreate) -> tuple[str | None, float | None]:
        prior = self.db.list_expenses(
            category=expense.category,
            end_date=expense.date,
            limit=self.rolling_window_size,
        )
        if len(prior) < self.min_category_history:
            return None, None

        avg = sum(item.amount for item in prior) / len(prior)
        if avg <= 0:
            return None, round(avg, 2)

        ratio = expense.amount / avg
        if ratio > self.spike_multiplier:
            reason = (
                f"Category spend spike: {expense.amount:.2f} {expense.currency} is "
                f"{ratio:.2f}x the {expense.category.value} rolling average of "
                f"{avg:.2f} {expense.currency} ({len(prior)} prior transactions)"
            )
            return reason, round(avg, 2)

        return None, round(avg, 2)

    def _check_budget_threshold(
        self, expense: ExpenseCreate
    ) -> tuple[Literal["none", "warning_90", "exceeded_100"], str | None, float | None, float | None]:
        budget = self.db.get_budget(expense.category)
        if budget is None:
            return "none", None, None, None

        month_str = expense.date.strftime("%Y-%m")
        totals = self.db.get_monthly_category_totals(month_str)
        current_spent = totals.get(expense.category, 0.0)
        projected = round(current_spent + expense.amount, 2)
        ratio = projected / budget.monthly_limit
        utilization_pct = round(ratio * 100.0, 2)

        if ratio >= self.budget_exceeded_ratio:
            qualifier = "exceeded" if projected > budget.monthly_limit else "reached"
            reason = (
                f"Budget {qualifier} (100%+): {expense.category.value} projected spend "
                f"{projected:.2f} / {budget.monthly_limit:.2f} {budget.currency} ({utilization_pct:.1f}%)"
            )
            return "exceeded_100", reason, projected, utilization_pct

        if ratio >= self.budget_warning_ratio:
            reason = (
                f"Budget warning (>=90%): {expense.category.value} projected spend "
                f"{projected:.2f} / {budget.monthly_limit:.2f} {budget.currency} ({utilization_pct:.1f}%)"
            )
            return "warning_90", reason, projected, utilization_pct

        return "none", None, projected, utilization_pct

    def check(self, expense: ExpenseCreate) -> AnomalyReport:
        """Analyze an incoming expense against historical data and monthly budgets."""
        reasons: list[str] = []

        dup_reason = self._check_duplicate(expense)
        if dup_reason:
            reasons.append(dup_reason)

        spike_reason, rolling_avg = self._check_category_spike(expense)
        if spike_reason:
            reasons.append(spike_reason)

        budget_level, budget_reason, projected, utilization_pct = self._check_budget_threshold(expense)
        if budget_reason:
            reasons.append(budget_reason)

        is_anomaly = bool(reasons)
        return AnomalyReport(
            is_anomaly=is_anomaly,
            is_duplicate=dup_reason is not None,
            is_category_spike=spike_reason is not None,
            budget_alert_level=budget_level,
            reasons=reasons,
            anomaly_reason="; ".join(reasons) if reasons else None,
            category_rolling_average=rolling_avg,
            projected_monthly_spend=projected,
            budget_utilization_pct=utilization_pct,
        )

    def inspect_and_annotate(
        self, expense: ExpenseCreate
    ) -> tuple[ExpenseCreate, AnomalyReport]:
        """Run anomaly detection and return an annotated copy of the ExpenseCreate model."""
        report = self.check(expense)
        annotated = expense.model_copy(
            update={
                "is_anomaly": report.is_anomaly,
                "anomaly_reason": report.anomaly_reason,
            }
        )
        return annotated, report
