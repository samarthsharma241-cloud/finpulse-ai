"""SQLite storage layer for expenses, budgets, and learned merchant overrides."""

from __future__ import annotations

import datetime as dt
import re
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from finpulse.schemas import (
    BudgetLimit,
    Category,
    CategoryBudgetSummary,
    ClassificationSource,
    ExpenseCreate,
    ExpenseRecord,
    MonthlySummary,
)

_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")

_UPDATABLE_EXPENSE_FIELDS = frozenset(
    {
        "merchant",
        "amount",
        "currency",
        "category",
        "date",
        "payment_mode",
        "raw_text",
        "classification_source",
        "confidence",
        "is_anomaly",
        "anomaly_reason",
    }
)


def normalize_merchant_key(merchant: str) -> str:
    """Normalize a merchant string for deterministic override lookup."""
    return " ".join(merchant.strip().lower().split())


def _validate_month(month: str) -> str:
    if not _MONTH_RE.match(month):
        raise ValueError(f"Invalid month '{month}'. Expected YYYY-MM format.")
    year, mon = map(int, month.split("-"))
    if not 1 <= mon <= 12:
        raise ValueError(f"Invalid month '{month}'. Month must be between 01 and 12.")
    return f"{year:04d}-{mon:02d}"


class ExpenseDB:
    """Clean SQLite wrapper with context-managed transactions and parameterized SQL."""

    def __init__(self, db_path: str | Path = "finpulse.db") -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = ":memory:" if self._is_memory else str(db_path)
        self._memory_conn: sqlite3.Connection | None = None
        if self._is_memory:
            self._memory_conn = self._create_connection()
        self.init_db()

    def _create_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection within an explicit transaction."""
        conn = self._memory_conn if self._is_memory else self._create_connection()
        assert conn is not None
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if not self._is_memory:
                conn.close()

    def close(self) -> None:
        """Close persistent in-memory connection if open."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def init_db(self) -> None:
        """Create tables and indexes if they do not exist."""
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS expenses (
                    id TEXT PRIMARY KEY,
                    merchant TEXT NOT NULL,
                    amount REAL NOT NULL CHECK(amount > 0),
                    currency TEXT NOT NULL DEFAULT 'INR',
                    category TEXT NOT NULL,
                    date TEXT NOT NULL,
                    payment_mode TEXT NOT NULL,
                    raw_text TEXT,
                    classification_source TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
                    is_anomaly INTEGER NOT NULL DEFAULT 0,
                    anomaly_reason TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_expenses_date ON expenses(date);
                CREATE INDEX IF NOT EXISTS idx_expenses_category ON expenses(category);
                CREATE INDEX IF NOT EXISTS idx_expenses_merchant ON expenses(merchant);

                CREATE TABLE IF NOT EXISTS budgets (
                    category TEXT PRIMARY KEY,
                    monthly_limit REAL NOT NULL CHECK(monthly_limit > 0),
                    currency TEXT NOT NULL DEFAULT 'INR',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS merchant_overrides (
                    merchant_key TEXT PRIMARY KEY,
                    merchant_display TEXT NOT NULL,
                    category TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _row_to_expense(row: sqlite3.Row) -> ExpenseRecord:
        return ExpenseRecord(
            id=row["id"],
            merchant=row["merchant"],
            amount=float(row["amount"]),
            currency=row["currency"],
            category=Category(row["category"]),
            date=dt.date.fromisoformat(row["date"]),
            payment_mode=row["payment_mode"],
            raw_text=row["raw_text"],
            classification_source=ClassificationSource(row["classification_source"]),
            confidence=float(row["confidence"]),
            is_anomaly=bool(row["is_anomaly"]),
            anomaly_reason=row["anomaly_reason"],
        )

    # ------------------------------------------------------------------
    # Expense CRUD
    # ------------------------------------------------------------------

    def create_expense(
        self,
        expense: ExpenseCreate,
        expense_id: str | None = None,
    ) -> ExpenseRecord:
        """Insert a validated expense and return the persisted ExpenseRecord."""
        record_id = expense_id or uuid.uuid4().hex
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO expenses (
                    id, merchant, amount, currency, category, date,
                    payment_mode, raw_text, classification_source,
                    confidence, is_anomaly, anomaly_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    expense.merchant,
                    float(expense.amount),
                    expense.currency,
                    expense.category.value,
                    expense.date.isoformat(),
                    expense.payment_mode,
                    expense.raw_text,
                    expense.classification_source.value,
                    float(expense.confidence),
                    int(expense.is_anomaly),
                    expense.anomaly_reason,
                    now,
                ),
            )
        return ExpenseRecord(id=record_id, **expense.model_dump())

    def get_expense(self, expense_id: str) -> ExpenseRecord | None:
        """Fetch a single expense by ID."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM expenses WHERE id = ?",
                (expense_id,),
            ).fetchone()
        return self._row_to_expense(row) if row else None

    def list_expenses(
        self,
        *,
        category: Category | None = None,
        month: str | None = None,
        start_date: dt.date | None = None,
        end_date: dt.date | None = None,
        anomalies_only: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ExpenseRecord]:
        """Query expenses with optional filters, ordered newest first."""
        clauses: list[str] = []
        params: list[Any] = []

        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        if month is not None:
            validated = _validate_month(month)
            clauses.append("substr(date, 1, 7) = ?")
            params.append(validated)
        if start_date is not None:
            clauses.append("date >= ?")
            params.append(start_date.isoformat())
        if end_date is not None:
            clauses.append("date <= ?")
            params.append(end_date.isoformat())
        if anomalies_only:
            clauses.append("is_anomaly = 1")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM expenses {where_sql} "
            "ORDER BY date DESC, created_at DESC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])

        with self.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_expense(row) for row in rows]

    def update_expense(self, expense_id: str, **updates: Any) -> ExpenseRecord | None:
        """Update allowed fields on an existing expense after Pydantic validation."""
        invalid_keys = set(updates) - _UPDATABLE_EXPENSE_FIELDS
        if invalid_keys:
            raise ValueError(f"Unsupported update field(s): {sorted(invalid_keys)}")

        existing = self.get_expense(expense_id)
        if existing is None:
            return None

        merged_data = existing.model_dump(exclude={"id"})
        merged_data.update(updates)
        validated = ExpenseCreate(**merged_data)

        with self.connection() as conn:
            conn.execute(
                """
                UPDATE expenses
                SET merchant = ?,
                    amount = ?,
                    currency = ?,
                    category = ?,
                    date = ?,
                    payment_mode = ?,
                    raw_text = ?,
                    classification_source = ?,
                    confidence = ?,
                    is_anomaly = ?,
                    anomaly_reason = ?
                WHERE id = ?
                """,
                (
                    validated.merchant,
                    float(validated.amount),
                    validated.currency,
                    validated.category.value,
                    validated.date.isoformat(),
                    validated.payment_mode,
                    validated.raw_text,
                    validated.classification_source.value,
                    float(validated.confidence),
                    int(validated.is_anomaly),
                    validated.anomaly_reason,
                    expense_id,
                ),
            )
        return ExpenseRecord(id=expense_id, **validated.model_dump())

    def delete_expense(self, expense_id: str) -> bool:
        """Delete an expense by ID. Returns True if a row was removed."""
        with self.connection() as conn:
            cursor = conn.execute("DELETE FROM expenses WHERE id = ?", (expense_id,))
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Category Budgets
    # ------------------------------------------------------------------

    def set_budget(self, budget: BudgetLimit) -> BudgetLimit:
        """Insert or update a monthly budget limit for a category."""
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO budgets (category, monthly_limit, currency, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(category) DO UPDATE SET
                    monthly_limit = excluded.monthly_limit,
                    currency = excluded.currency,
                    updated_at = excluded.updated_at
                """,
                (budget.category.value, float(budget.monthly_limit), budget.currency, now),
            )
        return budget

    def get_budget(self, category: Category) -> BudgetLimit | None:
        """Return the configured budget for a category, if any."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT category, monthly_limit, currency FROM budgets WHERE category = ?",
                (category.value,),
            ).fetchone()
        if row is None:
            return None
        return BudgetLimit(
            category=Category(row["category"]),
            monthly_limit=float(row["monthly_limit"]),
            currency=row["currency"],
        )

    def list_budgets(self) -> list[BudgetLimit]:
        """Return all configured category budgets ordered by category name."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT category, monthly_limit, currency FROM budgets ORDER BY category ASC"
            ).fetchall()
        return [
            BudgetLimit(
                category=Category(row["category"]),
                monthly_limit=float(row["monthly_limit"]),
                currency=row["currency"],
            )
            for row in rows
        ]

    def delete_budget(self, category: Category) -> bool:
        """Delete a category budget. Returns True if a row was deleted."""
        with self.connection() as conn:
            cursor = conn.execute(
                "DELETE FROM budgets WHERE category = ?",
                (category.value,),
            )
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Merchant Overrides (Human-in-the-Loop)
    # ------------------------------------------------------------------

    def save_merchant_override(self, merchant: str, category: Category) -> None:
        """Persist a user-defined merchant -> category mapping."""
        key = normalize_merchant_key(merchant)
        if not key:
            raise ValueError("merchant must not be blank")
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO merchant_overrides (
                    merchant_key, merchant_display, category, updated_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(merchant_key) DO UPDATE SET
                    merchant_display = excluded.merchant_display,
                    category = excluded.category,
                    updated_at = excluded.updated_at
                """,
                (key, " ".join(merchant.strip().split()), category.value, now),
            )

    def get_merchant_override(self, merchant: str) -> Category | None:
        """Look up a learned category override for the given merchant."""
        key = normalize_merchant_key(merchant)
        if not key:
            return None
        with self.connection() as conn:
            row = conn.execute(
                "SELECT category FROM merchant_overrides WHERE merchant_key = ?",
                (key,),
            ).fetchone()
        return Category(row["category"]) if row else None

    def list_merchant_overrides(self) -> dict[str, Category]:
        """Return all merchant overrides keyed by normalized merchant name."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT merchant_key, category FROM merchant_overrides ORDER BY merchant_key ASC"
            ).fetchall()
        return {row["merchant_key"]: Category(row["category"]) for row in rows}

    def delete_merchant_override(self, merchant: str) -> bool:
        """Remove a learned merchant override."""
        key = normalize_merchant_key(merchant)
        if not key:
            return False
        with self.connection() as conn:
            cursor = conn.execute(
                "DELETE FROM merchant_overrides WHERE merchant_key = ?",
                (key,),
            )
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Monthly Reporting
    # ------------------------------------------------------------------

    def get_monthly_category_totals(self, month: str) -> dict[Category, float]:
        """Return total spending per category for a given YYYY-MM month."""
        validated = _validate_month(month)
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT category, ROUND(SUM(amount), 2) AS total
                FROM expenses
                WHERE substr(date, 1, 7) = ?
                GROUP BY category
                ORDER BY total DESC
                """,
                (validated,),
            ).fetchall()
        return {Category(row["category"]): float(row["total"]) for row in rows}

    def get_monthly_summary(self, month: str, currency: str = "INR") -> MonthlySummary:
        """Build a full monthly spend and budget-tracking summary."""
        validated = _validate_month(month)
        with self.connection() as conn:
            stats_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS expense_count,
                    COALESCE(ROUND(SUM(amount), 2), 0.0) AS total_spent,
                    COALESCE(SUM(is_anomaly), 0) AS anomaly_count
                FROM expenses
                WHERE substr(date, 1, 7) = ?
                """,
                (validated,),
            ).fetchone()

        category_totals = self.get_monthly_category_totals(validated)
        budgets_by_cat = {b.category: b for b in self.list_budgets()}

        all_categories = set(category_totals.keys()) | set(budgets_by_cat.keys())
        budget_status: dict[Category, CategoryBudgetSummary] = {}

        for cat in sorted(all_categories, key=lambda c: c.value):
            spent = category_totals.get(cat, 0.0)
            budget = budgets_by_cat.get(cat)
            if budget is not None:
                remaining = round(budget.monthly_limit - spent, 2)
                utilization_pct = round((spent / budget.monthly_limit) * 100.0, 2)
                is_over = spent > budget.monthly_limit
                budget_status[cat] = CategoryBudgetSummary(
                    category=cat,
                    spent=spent,
                    budget_limit=budget.monthly_limit,
                    remaining=remaining,
                    utilization_pct=utilization_pct,
                    is_over_budget=is_over,
                )
            else:
                budget_status[cat] = CategoryBudgetSummary(
                    category=cat,
                    spent=spent,
                )

        return MonthlySummary(
            month=validated,
            currency=currency.upper(),
            total_spent=float(stats_row["total_spent"]) if stats_row else 0.0,
            expense_count=int(stats_row["expense_count"]) if stats_row else 0,
            anomaly_count=int(stats_row["anomaly_count"]) if stats_row else 0,
            category_totals=category_totals,
            budget_status=budget_status,
        )
