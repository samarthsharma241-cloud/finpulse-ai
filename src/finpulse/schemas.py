"""Pydantic v2 data models and enums for FinPulse AI."""

from __future__ import annotations

import datetime as dt
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Category(StrEnum):
    """Supported expense categories."""

    FOOD_DINING = "FOOD_DINING"
    GROCERIES = "GROCERIES"
    TRANSPORT = "TRANSPORT"
    SHOPPING = "SHOPPING"
    UTILITIES = "UTILITIES"
    SUBSCRIPTIONS = "SUBSCRIPTIONS"
    HEALTH = "HEALTH"
    TRAVEL = "TRAVEL"
    ENTERTAINMENT = "ENTERTAINMENT"
    EDUCATION = "EDUCATION"
    OTHER = "OTHER"


class ClassificationSource(StrEnum):
    """Origin of an expense's category classification."""

    RULE = "rule"
    USER_OVERRIDE = "user_override"
    AI_FALLBACK = "ai_fallback"


class ExpenseCreate(BaseModel):
    """Input schema for creating a new expense record."""

    model_config = ConfigDict(str_strip_whitespace=True)

    merchant: str = Field(..., min_length=1, max_length=200)
    amount: float = Field(..., gt=0, description="Positive transaction amount.")
    currency: str = Field(default="INR", min_length=3, max_length=10)
    category: Category = Category.OTHER
    date: dt.date
    payment_mode: str = Field(default="UPI", min_length=1, max_length=50)
    raw_text: str | None = None
    classification_source: ClassificationSource = ClassificationSource.RULE
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    is_anomaly: bool = False
    anomaly_reason: str | None = None

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        return value.upper()

    @field_validator("merchant")
    @classmethod
    def validate_merchant_not_blank(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("merchant must not be blank")
        return cleaned


class ExpenseRecord(ExpenseCreate):
    """Persisted expense record including its unique identifier."""

    id: str = Field(..., min_length=1)


class BudgetLimit(BaseModel):
    """Monthly spending limit configured for a category."""

    model_config = ConfigDict(str_strip_whitespace=True)

    category: Category
    monthly_limit: float = Field(..., gt=0)
    currency: str = Field(default="INR", min_length=3, max_length=10)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        return value.upper()


class CategoryBudgetSummary(BaseModel):
    """Per-category spend vs. budget breakdown for a month."""

    category: Category
    spent: float = Field(default=0.0, ge=0.0)
    budget_limit: float | None = Field(default=None, gt=0)
    remaining: float | None = None
    utilization_pct: float | None = Field(default=None, ge=0.0)
    is_over_budget: bool = False


class MonthlySummary(BaseModel):
    """Aggregated monthly spending and budget status report."""

    month: str = Field(..., pattern=r"^\d{4}-\d{2}$", description="Month in YYYY-MM format.")
    currency: str = "INR"
    total_spent: float = Field(default=0.0, ge=0.0)
    expense_count: int = Field(default=0, ge=0)
    anomaly_count: int = Field(default=0, ge=0)
    category_totals: dict[Category, float] = Field(default_factory=dict)
    budget_status: dict[Category, CategoryBudgetSummary] = Field(default_factory=dict)


class ClassificationResult(BaseModel):
    """Result returned by the deterministic classifier."""

    category: Category
    confidence: float = Field(..., ge=0.0, le=1.0)
    source: ClassificationSource
    matched_rule: str | None = None


class ExtractedExpenseFields(BaseModel):
    """Structured fields extracted deterministically from raw text or CSV."""

    merchant: str | None = None
    amount: float | None = Field(default=None, gt=0)
    currency: str = "INR"
    date: dt.date | None = None
    payment_mode: str = "Unknown"
    raw_text: str
