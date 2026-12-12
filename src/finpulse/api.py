"""FastAPI REST API and static dashboard server for FinPulse AI."""

from __future__ import annotations

import csv
import datetime as dt
import io
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from finpulse.anomalies import AnomalyDetector, AnomalyReport
from finpulse.db import ExpenseDB, normalize_merchant_key
from finpulse.extractor import ExpenseExtractor, ExtractionResult, ExtractionSource
from finpulse.schemas import (
    BudgetLimit,
    Category,
    CategoryBudgetSummary,
    ClassificationSource,
    ExpenseRecord,
)
from finpulse.seed import seed_demo_data

def _resolve_static_dir() -> Path:
    """Locate static dashboard assets across editable, wheel, and CWD layouts."""
    pkg_dir = Path(__file__).resolve().parent
    candidates = (
        pkg_dir / "static",
        pkg_dir.parents[1] / "static",
        Path.cwd() / "static",
    )
    for candidate in candidates:
        if (candidate / "index.html").is_file():
            return candidate
    return candidates[0]


_STATIC_DIR = _resolve_static_dir()

_CSV_HEADER_HINTS = frozenset(
    {"date", "txn_date", "transaction_date", "merchant", "description", "narration", "payee", "amount", "debit"}
)


class ParseExpensesRequest(BaseModel):
    """Request payload for ingesting raw SMS, receipt text, batch lines, or CSV rows."""

    raw_text: str | None = None
    lines: list[str] | None = None
    is_csv: bool = False
    default_date: dt.date | None = None


class ParsedExpenseItem(BaseModel):
    """Single ingested expense alongside extraction telemetry and anomaly report."""

    record: ExpenseRecord
    extraction_source: ExtractionSource
    latency_ms: float
    used_llm: bool
    anomaly: AnomalyReport


class ParseExpensesResponse(BaseModel):
    """Response returned by POST /api/expenses/parse."""

    count: int
    expenses: list[ParsedExpenseItem]
    errors: list[dict[str, str]] = Field(default_factory=list)


class CategoryUpdateRequest(BaseModel):
    """Payload for re-classifying an expense and teaching the merchant override rule."""

    category: Category
    save_override: bool = True


class CategoryUpdateResponse(BaseModel):
    """Response returned after updating an expense category."""

    expense: ExpenseRecord
    override_saved: bool
    merchant_key: str


class SummaryResponse(BaseModel):
    """Extended monthly summary including budget utilization and source telemetry."""

    month: str
    currency: str
    total_spent: float
    expense_count: int
    anomaly_count: int
    category_totals: dict[Category, float]
    budget_status: dict[Category, CategoryBudgetSummary]
    total_budget_limit: float
    total_budget_remaining: float
    overall_budget_utilization_pct: float
    classification_sources: dict[str, int]
    auto_classified_pct: float


class SeedDemoRequest(BaseModel):
    """Optional configuration for demo data seeding."""

    reset: bool = False
    month: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}$")


class SeedDemoResponse(BaseModel):
    """Response returned after loading sample demo data."""

    expenses_created: int
    budgets_configured: int
    month: str


def _looks_like_csv_header(line: str) -> bool:
    cols = {c.strip().lower() for c in next(csv.reader(io.StringIO(line)), [])}
    return len(cols & _CSV_HEADER_HINTS) >= 2


def _parse_single_or_batch(
    payload: ParseExpensesRequest,
    extractor: ExpenseExtractor,
) -> tuple[list[ExtractionResult], list[dict[str, str]]]:
    results: list[ExtractionResult] = []
    errors: list[dict[str, str]] = []

    if payload.lines is not None:
        raw_items = [line.strip() for line in payload.lines if line and line.strip()]
        if not raw_items:
            raise HTTPException(status_code=422, detail="No non-empty lines provided.")
        for item in raw_items:
            try:
                results.append(
                    extractor.extract(
                        item,
                        default_date=payload.default_date,
                        is_csv=payload.is_csv,
                    )
                )
            except Exception as exc:
                errors.append({"input": item, "error": str(exc)})
        return results, errors

    raw_text = (payload.raw_text or "").strip()
    if not raw_text:
        raise HTTPException(status_code=422, detail="Either raw_text or lines must be provided.")

    non_empty_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    if payload.is_csv:
        if len(non_empty_lines) >= 2 and _looks_like_csv_header(non_empty_lines[0]):
            reader = csv.DictReader(io.StringIO("\n".join(non_empty_lines)))
            for row in reader:
                try:
                    results.append(
                        extractor.extract(row, default_date=payload.default_date, is_csv=True)
                    )
                except Exception as exc:
                    errors.append({"input": str(row), "error": str(exc)})
        else:
            for line in non_empty_lines:
                try:
                    results.append(
                        extractor.extract(line, default_date=payload.default_date, is_csv=True)
                    )
                except Exception as exc:
                    errors.append({"input": line, "error": str(exc)})
        return results, errors

    # Multi-line text: try each line as a batch item first; if it looks like one multi-line
    # receipt (only 0 or 1 lines succeed independently), fall back to parsing whole text.
    if len(non_empty_lines) > 1:
        line_results: list[ExtractionResult] = []
        line_errors: list[dict[str, str]] = []
        for line in non_empty_lines:
            try:
                line_results.append(
                    extractor.extract(line, default_date=payload.default_date, is_csv=False)
                )
            except Exception as exc:
                line_errors.append({"input": line, "error": str(exc)})

        if len(line_results) >= 2 or (len(line_results) == 1 and not line_errors):
            return line_results, line_errors

        # Attempt single multi-line receipt parsing
        try:
            single = extractor.extract(raw_text, default_date=payload.default_date, is_csv=False)
            return [single], []
        except Exception:
            return line_results, line_errors

    try:
        results.append(
            extractor.extract(raw_text, default_date=payload.default_date, is_csv=False)
        )
    except Exception as exc:
        errors.append({"input": raw_text, "error": str(exc)})

    return results, errors


def create_app(
    *,
    db_path: str | Path | None = None,
    extractor: ExpenseExtractor | None = None,
) -> FastAPI:
    """Create and configure the FinPulse AI FastAPI application."""
    resolved_db_path = db_path if db_path is not None else os.getenv("DB_PATH", "finpulse.db")
    db = ExpenseDB(resolved_db_path)
    ext = extractor if extractor is not None else ExpenseExtractor(db=db)
    detector = AnomalyDetector(db=db)

    app = FastAPI(
        title="FinPulse AI",
        version="0.1.0",
        description="Hybrid rule + LLM expense intelligence, anomaly detection, and budget tracking.",
    )
    app.state.db = db
    app.state.extractor = ext
    app.state.detector = detector

    @app.get("/", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        index_file = _STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Dashboard static/index.html not found.")
        return FileResponse(index_file)

    @app.get("/health")
    def healthcheck() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/expenses/parse", response_model=ParseExpensesResponse, status_code=201)
    def parse_and_ingest_expenses(
        payload: ParseExpensesRequest,
        request: Request,
    ) -> ParseExpensesResponse:
        app_db: ExpenseDB = request.app.state.db
        app_ext: ExpenseExtractor = request.app.state.extractor
        app_det: AnomalyDetector = request.app.state.detector

        extractions, errors = _parse_single_or_batch(payload, app_ext)
        if not extractions and errors:
            raise HTTPException(status_code=422, detail=errors[0]["error"])

        ingested: list[ParsedExpenseItem] = []
        for ext_res in extractions:
            annotated, anomaly_report = app_det.inspect_and_annotate(ext_res.expense)
            saved = app_db.create_expense(annotated)
            ingested.append(
                ParsedExpenseItem(
                    record=saved,
                    extraction_source=ext_res.source,
                    latency_ms=ext_res.latency_ms,
                    used_llm=ext_res.used_llm,
                    anomaly=anomaly_report,
                )
            )

        return ParseExpensesResponse(
            count=len(ingested),
            expenses=ingested,
            errors=errors,
        )

    @app.get("/api/expenses", response_model=list[ExpenseRecord])
    def list_expenses(
        request: Request,
        month: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}$"),
        category: Category | None = Query(default=None),
        anomalies_only: bool = Query(default=False),
        limit: int = Query(default=200, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> list[ExpenseRecord]:
        app_db: ExpenseDB = request.app.state.db
        try:
            return app_db.list_expenses(
                month=month,
                category=category,
                anomalies_only=anomalies_only,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/api/expenses/{expense_id}")
    def delete_expense(expense_id: str, request: Request) -> dict[str, Any]:
        app_db: ExpenseDB = request.app.state.db
        deleted = app_db.delete_expense(expense_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Expense not found.")
        return {"deleted": True, "id": expense_id}

    @app.patch("/api/expenses/{expense_id}/category", response_model=CategoryUpdateResponse)
    def update_expense_category(
        expense_id: str,
        payload: CategoryUpdateRequest,
        request: Request,
    ) -> CategoryUpdateResponse:
        app_db: ExpenseDB = request.app.state.db
        updated = app_db.update_expense(
            expense_id,
            category=payload.category,
            classification_source=ClassificationSource.USER_OVERRIDE,
            confidence=1.0,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Expense not found.")

        if payload.save_override:
            app_db.save_merchant_override(updated.merchant, payload.category)

        return CategoryUpdateResponse(
            expense=updated,
            override_saved=payload.save_override,
            merchant_key=normalize_merchant_key(updated.merchant),
        )

    @app.get("/api/summary", response_model=SummaryResponse)
    def get_monthly_summary(
        request: Request,
        month: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}$"),
    ) -> SummaryResponse:
        app_db: ExpenseDB = request.app.state.db
        target_month = month or dt.date.today().strftime("%Y-%m")
        try:
            base = app_db.get_monthly_summary(target_month)
            expenses = app_db.list_expenses(month=target_month, limit=1000)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        source_counts: dict[str, int] = {
            ClassificationSource.RULE.value: 0,
            ClassificationSource.USER_OVERRIDE.value: 0,
            ClassificationSource.AI_FALLBACK.value: 0,
        }
        high_conf_auto = 0
        for exp in expenses:
            key = exp.classification_source.value
            source_counts[key] = source_counts.get(key, 0) + 1
            if (
                exp.classification_source
                in {ClassificationSource.RULE, ClassificationSource.USER_OVERRIDE}
                and exp.confidence >= 0.75
            ):
                high_conf_auto += 1

        auto_pct = round((high_conf_auto / len(expenses)) * 100.0, 1) if expenses else 100.0

        budgets = app_db.list_budgets()
        total_budget_limit = round(sum(b.monthly_limit for b in budgets), 2)
        budgeted_spent = round(
            sum(base.category_totals.get(b.category, 0.0) for b in budgets),
            2,
        )
        total_budget_remaining = round(total_budget_limit - budgeted_spent, 2)
        overall_util = (
            round((budgeted_spent / total_budget_limit) * 100.0, 2)
            if total_budget_limit > 0
            else 0.0
        )

        return SummaryResponse(
            month=base.month,
            currency=base.currency,
            total_spent=base.total_spent,
            expense_count=base.expense_count,
            anomaly_count=base.anomaly_count,
            category_totals=base.category_totals,
            budget_status=base.budget_status,
            total_budget_limit=total_budget_limit,
            total_budget_remaining=total_budget_remaining,
            overall_budget_utilization_pct=overall_util,
            classification_sources=source_counts,
            auto_classified_pct=auto_pct,
        )

    @app.get("/api/budgets", response_model=list[BudgetLimit])
    def list_budgets(request: Request) -> list[BudgetLimit]:
        app_db: ExpenseDB = request.app.state.db
        return app_db.list_budgets()

    @app.post("/api/budgets", response_model=BudgetLimit, status_code=201)
    def set_budget(budget: BudgetLimit, request: Request) -> BudgetLimit:
        app_db: ExpenseDB = request.app.state.db
        return app_db.set_budget(budget)

    @app.post("/api/demo/seed", response_model=SeedDemoResponse, status_code=201)
    def seed_demo(
        request: Request,
        payload: SeedDemoRequest | None = None,
    ) -> SeedDemoResponse:
        app_db: ExpenseDB = request.app.state.db
        app_ext: ExpenseExtractor = request.app.state.extractor
        app_det: AnomalyDetector = request.app.state.detector

        req = payload or SeedDemoRequest()
        ref_date = (
            dt.date.fromisoformat(f"{req.month}-11")
            if req.month
            else dt.date.today()
        )
        res = seed_demo_data(
            app_db,
            extractor=app_ext,
            detector=app_det,
            reference_date=ref_date,
            reset=req.reset,
        )
        return SeedDemoResponse(
            expenses_created=res.expenses_created,
            budgets_configured=res.budgets_configured,
            month=res.month,
        )

    return app


app = create_app()
