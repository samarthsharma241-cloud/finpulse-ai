"""Hybrid expense extractor: deterministic rules -> LLM JSON-schema fallback -> local heuristics."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from enum import StrEnum
from typing import Any, Mapping

import httpx
from pydantic import BaseModel, Field, ValidationError

from finpulse.db import ExpenseDB
from finpulse.rules import (
    classify_expense,
    parse_csv_row,
    parse_raw_alert,
)
from finpulse.schemas import (
    Category,
    ClassificationSource,
    ExpenseCreate,
    ExtractedExpenseFields,
)


class ExtractionSource(StrEnum):
    """Origin of an extraction + classification pass."""

    RULE = "rule"
    USER_OVERRIDE = "user_override"
    AI_FALLBACK = "ai_fallback"
    HEURISTIC_FALLBACK = "heuristic_fallback"


class ExtractionResult(BaseModel):
    """Structured output and telemetry from ExpenseExtractor."""

    expense: ExpenseCreate
    source: ExtractionSource
    latency_ms: float = Field(..., ge=0.0)
    used_llm: bool = False
    llm_error: str | None = None


class _LLMExpensePayload(BaseModel):
    """Strict schema validated against LLM structured JSON output."""

    merchant: str = Field(..., min_length=1, max_length=200)
    amount: float = Field(..., gt=0)
    currency: str = Field(default="INR", min_length=3, max_length=10)
    category: Category = Category.OTHER
    date: dt.date | None = None
    payment_mode: str = Field(default="Unknown", min_length=1, max_length=50)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


_EXPENSE_JSON_SCHEMA: dict[str, Any] = {
    "name": "expense_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "merchant": {"type": "string"},
            "amount": {"type": "number"},
            "currency": {"type": "string"},
            "category": {
                "type": "string",
                "enum": [c.value for c in Category],
            },
            "date": {"type": ["string", "null"], "description": "ISO YYYY-MM-DD date or null"},
            "payment_mode": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
        "required": [
            "merchant",
            "amount",
            "currency",
            "category",
            "date",
            "payment_mode",
            "confidence",
        ],
    },
}

_BARE_NUMBER_RE = re.compile(
    r"(?:debited|spent|paid|amount|amt|total|bill|rs\.?|inr|₹|\$|usd|eur|€|gbp|£)?\s*"
    r"(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)

_FILLER_TOKENS = frozenset(
    {
        "rs",
        "inr",
        "usd",
        "eur",
        "gbp",
        "debited",
        "credited",
        "spent",
        "paid",
        "payment",
        "amount",
        "amt",
        "from",
        "to",
        "at",
        "on",
        "via",
        "using",
        "for",
        "with",
        "your",
        "account",
        "acct",
        "bank",
        "card",
        "upi",
        "ref",
        "txn",
        "utr",
        "vpa",
        "towards",
        "the",
        "and",
        "of",
    }
)


def _strip_json_fences(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _heuristic_amount(raw_text: str) -> float | None:
    """Best-effort amount extraction when explicit currency prefix/suffix is absent."""
    # Avoid picking up card last-4 digits like 'xx4567' or dates like '2026-12-10' or '11-12-2026'
    sanitized = re.sub(r"\b(?:xx|\*+)\d+\b", " ", raw_text, flags=re.IGNORECASE)
    sanitized = re.sub(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", " ", sanitized)
    sanitized = re.sub(r"\b(?:ref|utr|txn|order|id)[:\s#-]*\d+\b", " ", sanitized, flags=re.IGNORECASE)

    candidates: list[float] = []
    for match in _BARE_NUMBER_RE.finditer(sanitized):
        num_str = match.group(1).replace(",", "")
        try:
            val = float(num_str)
        except ValueError:
            continue
        if val > 0:
            candidates.append(val)

    return candidates[0] if candidates else None


def _heuristic_merchant(raw_text: str) -> str:
    """Best-effort merchant extraction from unstructured text."""
    # Remove dates, masked accounts, amounts, and common boilerplate tokens
    cleaned = re.sub(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", " ", raw_text)
    cleaned = re.sub(r"\b(?:xx|\*+)\d+\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?:rs\.?|inr|₹|usd|\$|eur|€|gbp|£)\s*\d[\d,]*(?:\.\d+)?", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b\d[\d,]*(?:\.\d+)?\b", " ", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9&'.\s-]", " ", cleaned)

    tokens = [
        tok
        for tok in cleaned.split()
        if tok.lower().strip(".-") not in _FILLER_TOKENS and len(tok.strip(".-")) > 1
    ]
    if not tokens:
        return "Unknown Merchant"
    return " ".join(tokens[:4]).title()


class ExpenseExtractor:
    """Extracts and classifies expenses with deterministic rules, LLM fallback, and offline heuristics."""

    def __init__(
        self,
        *,
        db: ExpenseDB | None = None,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        confidence_threshold: float = 0.75,
        timeout: float = 15.0,
        max_retries: int = 1,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.db = db
        self._explicit_api_key = api_key
        self._explicit_model = model
        self._explicit_base_url = base_url
        self.confidence_threshold = confidence_threshold
        self.timeout = timeout
        self.max_retries = max_retries
        self._http_client = http_client

    def _get_api_key(self) -> str:
        key = self._explicit_api_key if self._explicit_api_key is not None else os.getenv("LLM_API_KEY", "")
        return key.strip()

    def _get_model(self) -> str:
        if self._explicit_model:
            return self._explicit_model
        return os.getenv("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

    def _get_base_url(self) -> str:
        if self._explicit_base_url:
            return self._explicit_base_url.rstrip("/")
        return os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    def _call_llm(self, raw_text: str, extracted: ExtractedExpenseFields) -> _LLMExpensePayload:
        api_key = self._get_api_key()
        url = f"{self._get_base_url()}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        system_prompt = (
            "You are a precise financial transaction parser. Extract merchant, positive amount, "
            "ISO currency code, category (from the allowed enum), ISO date (YYYY-MM-DD or null), "
            "payment_mode (UPI, Card, NetBanking, Cash, or Unknown), and confidence (0.0-1.0)."
        )
        user_prompt = (
            f"Raw transaction text: {raw_text}\n"
            f"Partial deterministic hints: merchant={extracted.merchant!r}, "
            f"amount={extracted.amount!r}, currency={extracted.currency!r}, "
            f"date={extracted.date.isoformat() if extracted.date else None!r}, "
            f"payment_mode={extracted.payment_mode!r}"
        )
        request_body = {
            "model": self._get_model(),
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": _EXPENSE_JSON_SCHEMA,
            },
        }

        last_exc: Exception | None = None
        attempts = 1 + max(0, self.max_retries)

        for _ in range(attempts):
            try:
                if self._http_client is not None:
                    response = self._http_client.post(
                        url,
                        headers=headers,
                        json=request_body,
                        timeout=self.timeout,
                    )
                else:
                    with httpx.Client(timeout=self.timeout) as client:
                        response = client.post(url, headers=headers, json=request_body)

                response.raise_for_status()
                body = response.json()
                choices = body.get("choices") or []
                if not choices:
                    raise ValueError("LLM response contained no choices")

                content = choices[0].get("message", {}).get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("LLM response message content is empty")

                cleaned_json = _strip_json_fences(content)
                data = json.loads(cleaned_json)
                return _LLMExpensePayload.model_validate(data)
            except (httpx.HTTPError, json.JSONDecodeError, ValidationError, KeyError, TypeError, ValueError) as exc:
                last_exc = exc

        assert last_exc is not None
        raise last_exc

    def _heuristic_fallback(
        self,
        extracted: ExtractedExpenseFields,
        *,
        default_date: dt.date | None,
        overrides: Mapping[str, Category] | None,
    ) -> ExpenseCreate:
        amount = extracted.amount
        if amount is None:
            amount = _heuristic_amount(extracted.raw_text)
        if amount is None:
            raise ValueError(f"Could not extract a positive amount from input: {extracted.raw_text!r}")

        merchant = extracted.merchant or _heuristic_merchant(extracted.raw_text)
        classification = classify_expense(
            merchant=merchant,
            raw_text=extracted.raw_text,
            overrides=overrides,
            db=self.db,
        )
        txn_date = extracted.date or default_date or dt.date.today()

        return ExpenseCreate(
            merchant=merchant,
            amount=amount,
            currency=extracted.currency,
            category=classification.category,
            date=txn_date,
            payment_mode=extracted.payment_mode,
            raw_text=extracted.raw_text,
            classification_source=classification.source,
            confidence=classification.confidence,
        )

    def extract(
        self,
        raw_input: str | Mapping[str, str],
        *,
        default_date: dt.date | None = None,
        is_csv: bool = False,
        overrides: Mapping[str, Category] | None = None,
    ) -> ExtractionResult:
        """Extract and classify an expense using rules first, then LLM or local heuristics."""
        start = time.perf_counter()

        extracted = (
            parse_csv_row(raw_input, default_date=default_date)
            if (is_csv or isinstance(raw_input, Mapping))
            else parse_raw_alert(raw_input, default_date=default_date)
        )

        # Deterministic classification attempt
        classification = classify_expense(
            merchant=extracted.merchant or "",
            raw_text=extracted.raw_text,
            overrides=overrides,
            db=self.db,
        )

        is_ambiguous = (
            extracted.merchant is None
            or not extracted.merchant.strip()
            or extracted.amount is None
            or classification.confidence < self.confidence_threshold
        )

        if not is_ambiguous:
            assert extracted.merchant is not None
            assert extracted.amount is not None
            expense = ExpenseCreate(
                merchant=extracted.merchant,
                amount=extracted.amount,
                currency=extracted.currency,
                category=classification.category,
                date=extracted.date or default_date or dt.date.today(),
                payment_mode=extracted.payment_mode,
                raw_text=extracted.raw_text,
                classification_source=classification.source,
                confidence=classification.confidence,
            )
            source = (
                ExtractionSource.USER_OVERRIDE
                if classification.source == ClassificationSource.USER_OVERRIDE
                else ExtractionSource.RULE
            )
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return ExtractionResult(
                expense=expense,
                source=source,
                latency_ms=elapsed_ms,
                used_llm=False,
            )

        # Ambiguous input: attempt LLM structured extraction if API key is configured
        llm_error: str | None = None
        if self._get_api_key():
            try:
                llm_payload = self._call_llm(extracted.raw_text, extracted)

                # Respect user overrides even when the merchant name came from the LLM
                override_check = classify_expense(
                    merchant=llm_payload.merchant,
                    raw_text=extracted.raw_text,
                    overrides=overrides,
                    db=self.db,
                )
                if override_check.source == ClassificationSource.USER_OVERRIDE:
                    final_category = override_check.category
                    final_confidence = 1.0
                    final_class_source = ClassificationSource.USER_OVERRIDE
                    final_source = ExtractionSource.USER_OVERRIDE
                else:
                    final_category = llm_payload.category
                    final_confidence = llm_payload.confidence
                    final_class_source = ClassificationSource.AI_FALLBACK
                    final_source = ExtractionSource.AI_FALLBACK

                expense = ExpenseCreate(
                    merchant=llm_payload.merchant,
                    amount=llm_payload.amount,
                    currency=llm_payload.currency,
                    category=final_category,
                    date=llm_payload.date or extracted.date or default_date or dt.date.today(),
                    payment_mode=(
                        extracted.payment_mode
                        if extracted.payment_mode != "Unknown"
                        else llm_payload.payment_mode
                    ),
                    raw_text=extracted.raw_text,
                    classification_source=final_class_source,
                    confidence=final_confidence,
                )
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
                return ExtractionResult(
                    expense=expense,
                    source=final_source,
                    latency_ms=elapsed_ms,
                    used_llm=True,
                )
            except Exception as exc:
                llm_error = f"{type(exc).__name__}: {exc}"

        # Offline / failure graceful fallback to local heuristics
        expense = self._heuristic_fallback(
            extracted,
            default_date=default_date,
            overrides=overrides,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return ExtractionResult(
            expense=expense,
            source=ExtractionSource.HEURISTIC_FALLBACK,
            latency_ms=elapsed_ms,
            used_llm=False,
            llm_error=llm_error,
        )
