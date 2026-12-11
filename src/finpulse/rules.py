"""Deterministic rule engine for expense classification and raw-text/CSV extraction."""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
from dataclasses import dataclass
from typing import Mapping

from finpulse.db import ExpenseDB, normalize_merchant_key
from finpulse.schemas import (
    Category,
    ClassificationResult,
    ClassificationSource,
    ExpenseCreate,
    ExtractedExpenseFields,
)


@dataclass(frozen=True)
class ClassificationRule:
    """Single regex-based deterministic classification rule."""

    name: str
    category: Category
    pattern: re.Pattern[str]
    confidence: float


def _rule(name: str, category: Category, regex: str, confidence: float) -> ClassificationRule:
    return ClassificationRule(
        name=name,
        category=category,
        pattern=re.compile(regex, re.IGNORECASE),
        confidence=confidence,
    )


# Ordered from most specific (brands / composite terms like Swiggy Instamart)
# to broader category keywords.
CLASSIFICATION_RULES: tuple[ClassificationRule, ...] = (
    # Groceries (placed before FOOD_DINING so Swiggy Instamart / Amazon Fresh match here first)
    _rule(
        "grocery_instant_delivery",
        Category.GROCERIES,
        r"\b(?:swiggy\s*instamart|instamart|blinkit|zepto|bigbasket|bbnow|bb\s*daily|dunzo|milkbasket|country\s*delight)\b",
        0.96,
    ),
    _rule(
        "grocery_supermarkets",
        Category.GROCERIES,
        r"\b(?:dmart|d-mart|reliance\s*fresh|jiomart|amazon\s*fresh|nature'?s\s*basket|spencer'?s|more\s*supermarket|star\s*bazaar|ratnadeep|spar)\b",
        0.95,
    ),
    _rule(
        "grocery_keywords",
        Category.GROCERIES,
        r"\b(?:grocer(?:y|ies)|supermarket|kirana|vegetables?|fruits?|dairy|provisions?)\b",
        0.84,
    ),
    # Food & Dining
    _rule(
        "food_delivery_brands",
        Category.FOOD_DINING,
        r"\b(?:swiggy|zomato|eatsure|box8|faasos|magicpin|ubereats|doordash)\b",
        0.96,
    ),
    _rule(
        "food_chains_cafes",
        Category.FOOD_DINING,
        r"\b(?:starbucks|third\s*wave\s*coffee|blue\s*tokai|cafe\s*coffee\s*day|ccd|mcdonald'?s|kfc|domino'?s|pizza\s*hut|burger\s*king|subway|haldiram'?s|barbeque\s*nation|chai\s*point|baskin\s*robbins|behrouz)\b",
        0.95,
    ),
    _rule(
        "food_keywords",
        Category.FOOD_DINING,
        r"\b(?:restaurant|cafe|coffee|bistro|bakery|diner|biryani|dining|kitchen|dhaba|sweet\s*mart|canteen|mess)\b",
        0.83,
    ),
    # Travel (placed before TRANSPORT so airlines/rail/hotels take precedence over cab keywords)
    _rule(
        "travel_booking_airlines_rail",
        Category.TRAVEL,
        r"\b(?:irctc|makemytrip|mmt|goibibo|cleartrip|easemytrip|yatra|indigo|air\s*india|vistara|akasa|spicejet|emirates|lufthansa|oyo|airbnb|booking\.com|agoda|taj\s*hotels?|marriott|hyatt|radisson)\b",
        0.95,
    ),
    _rule(
        "travel_keywords",
        Category.TRAVEL,
        r"\b(?:flight|airlines?|airways|airport|hotel|resort|homestay|railway|train\s*ticket|boarding\s*pass|luggage)\b",
        0.85,
    ),
    # Transport
    _rule(
        "transport_rideshare_transit",
        Category.TRANSPORT,
        r"\b(?:uber|ola|rapido|namma\s*yatri|blusmart|meru|dmrc|bmrcl|metro\s*rail|fastag|nhai)\b",
        0.95,
    ),
    _rule(
        "transport_fuel",
        Category.TRANSPORT,
        r"\b(?:indianoil|indian\s*oil|iocl|bharat\s*petroleum|bpcl|hpcl|hindustan\s*petroleum|shell\s*fuel|nayara|petrol|diesel|cng|fuel\s*station|parking|toll\s*plaza|cab|auto\s*rickshaw|taxi)\b",
        0.88,
    ),
    # Subscriptions (placed before SHOPPING/UTILITIES for Amazon Prime, Apple One, etc.)
    _rule(
        "subscriptions_digital",
        Category.SUBSCRIPTIONS,
        r"\b(?:netflix|spotify|youtube\s*premium|amazon\s*prime|prime\s*video|hotstar|jiohotstar|disney\+|sonyliv|zee5|apple\s*one|apple\s*music|icloud|google\s*one|chatgpt|openai|claude|anthropic|github|adobe|microsoft\s*365|notion|figma|dropbox|audible)\b",
        0.95,
    ),
    _rule(
        "subscriptions_keywords",
        Category.SUBSCRIPTIONS,
        r"\b(?:subscription|membership|saas|monthly\s*plan|annual\s*plan|renewal)\b",
        0.82,
    ),
    # Utilities
    _rule(
        "utilities_providers",
        Category.UTILITIES,
        r"\b(?:bescom|tata\s*power|adani\s*electricity|msedcl|mahavitaran|bses|cesc|tneb|bwssb|airtel|jio\s*(?:fiber|prepaid|postpaid)?|vodafone|vi\s*postpaid|bsnl|act\s*fibernet|hathway|indane|hp\s*gas|bharat\s*gas|mahanagar\s*gas|igl)\b",
        0.94,
    ),
    _rule(
        "utilities_keywords",
        Category.UTILITIES,
        r"\b(?:electricity|power\s*bill|water\s*bill|broadband|wifi|internet\s*bill|gas\s*bill|lpg|postpaid|mobile\s*recharge|dth|utility)\b",
        0.85,
    ),
    # Health
    _rule(
        "health_providers",
        Category.HEALTH,
        r"\b(?:apollo\s*(?:pharmacy|hospital|clinic)?|pharmeasy|1mg|tata\s*1mg|netmeds|medplus|practo|cult\.?fit|manipal\s*hospital|fortis|max\s*healthcare|narayana\s*health|thyrocare|lal\s*pathlabs?)\b",
        0.95,
    ),
    _rule(
        "health_keywords",
        Category.HEALTH,
        r"\b(?:pharmacy|chemist|hospital|clinic|doctor|medical|medicine|diagnostic|lab\s*test|dental|opticals|fitness|gym)\b",
        0.84,
    ),
    # Entertainment
    _rule(
        "entertainment_brands",
        Category.ENTERTAINMENT,
        r"\b(?:bookmyshow|pvr|inox|cinepolis|district\s*by\s*zomato|paytm\s*insider|steam|playstation|xbox|nintendo|epic\s*games)\b",
        0.95,
    ),
    _rule(
        "entertainment_keywords",
        Category.ENTERTAINMENT,
        r"\b(?:cinema|movie|multiplex|concert|theatre|theater|comedy\s*show|bowling|arcade|amusement\s*park|gaming)\b",
        0.83,
    ),
    # Education
    _rule(
        "education_brands",
        Category.EDUCATION,
        r"\b(?:coursera|udemy|edx|unacademy|physics\s*wallah|byju'?s|khan\s*academy|duolingo|pluralsight|oreilly|o'reilly|sapna\s*book|crossword\s*books?)\b",
        0.94,
    ),
    _rule(
        "education_keywords",
        Category.EDUCATION,
        r"\b(?:tuition|university|college|school\s*fee|course|certification|exam\s*fee|textbook|bookstore|stationery)\b",
        0.83,
    ),
    # Shopping
    _rule(
        "shopping_brands",
        Category.SHOPPING,
        r"\b(?:amazon|flipkart|myntra|ajio|nykaa|meesho|tatacliq|decathlon|ikea|croma|reliance\s*digital|vijay\s*sales|apple\s*store|zara|h&m|uniqlo|westside|pantaloons|lenskart)\b",
        0.93,
    ),
    _rule(
        "shopping_keywords",
        Category.SHOPPING,
        r"\b(?:apparel|clothing|footwear|electronics|gadget|furniture|department\s*store|retail|shopping)\b",
        0.80,
    ),
)

_CURRENCY_MAP = {
    "rs": "INR",
    "rs.": "INR",
    "inr": "INR",
    "₹": "INR",
    "$": "USD",
    "usd": "USD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
}

_AMOUNT_PATTERN = re.compile(
    r"(?:(?P<curr_prefix>rs\.?|inr|₹|usd|\$|eur|€|gbp|£)\s*(?P<amt_prefix>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
    r"|(?P<amt_suffix>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)\s*(?P<curr_suffix>inr|usd|eur|gbp|rs\.?))",
    re.IGNORECASE,
)

_DATE_ISO_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_DATE_DMY_NUM_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{2,4})\b")
_DATE_DMY_MON_RE = re.compile(
    r"\b(\d{1,2})[\s-]+(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*[\s,-]+(\d{2,4})\b",
    re.IGNORECASE,
)

_MONTH_ABBR = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

_UPI_HANDLE_RE = re.compile(r"\b([a-z0-9._-]+@[a-z0-9.-]+)\b", re.IGNORECASE)

_MERCHANT_EXTRACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:to\s+vpa|vpa)\s+([a-z0-9._-]+@[a-z0-9.-]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:at|towards|paid\s+to|sent\s+to|transferred\s+to|to)\s+"
        r"([A-Za-z0-9&*._'/-]+(?:\s+[A-Za-z0-9&*._'/-]+){0,4}?)"
        r"(?=\s+(?:on|via|using|from|for|ref|utr|txn|upi)\b|\s*\(|[.,;](?=\s|$)|$)",
        re.IGNORECASE,
    ),
)

_PAYMENT_MODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("UPI", re.compile(r"\b(?:upi|vpa|gpay|google\s*pay|phonepe|paytm|bhim)\b|@[a-z0-9.-]+", re.IGNORECASE)),
    ("NetBanking", re.compile(r"\b(?:net\s*banking|imps|neft|rtgs)\b", re.IGNORECASE)),
    ("Card", re.compile(r"\b(?:credit\s*card|debit\s*card|card\s*(?:xx|x+|\*+)?\d*|visa|mastercard|rupay|pos)\b", re.IGNORECASE)),
    ("Cash", re.compile(r"\bcash\b", re.IGNORECASE)),
)


def _clean_upi_handle_to_merchant(handle: str) -> str:
    """Convert a UPI VPA like 'swiggy.bd@icici' into a cleaner merchant label."""
    local_part = handle.split("@", 1)[0]
    cleaned = re.sub(r"[._-]+", " ", local_part)
    # Strip trailing payment-gateway tags like 'bd', 'pay', 'upi' when standalone
    tokens = [tok for tok in cleaned.split() if tok.lower() not in {"bd", "pay", "upi", "rzp"}]
    candidate = " ".join(tokens) if tokens else local_part
    return candidate.title()


def classify_expense(
    merchant: str,
    raw_text: str | None = None,
    *,
    overrides: Mapping[str, Category] | None = None,
    db: ExpenseDB | None = None,
) -> ClassificationResult:
    """Classify an expense deterministically using overrides first, then regex rules."""
    normalized_merchant = normalize_merchant_key(merchant)

    # 1. Check explicit overrides mapping or DB overrides (confidence = 1.0)
    if overrides:
        normalized_map = {normalize_merchant_key(k): v for k, v in overrides.items()}
        if normalized_merchant in normalized_map:
            return ClassificationResult(
                category=normalized_map[normalized_merchant],
                confidence=1.0,
                source=ClassificationSource.USER_OVERRIDE,
                matched_rule="merchant_override",
            )

    if db is not None and normalized_merchant:
        db_override = db.get_merchant_override(merchant)
        if db_override is not None:
            return ClassificationResult(
                category=db_override,
                confidence=1.0,
                source=ClassificationSource.USER_OVERRIDE,
                matched_rule="merchant_override",
            )

    # 2. Match against merchant name first (strongest signal)
    merchant_search_target = merchant.replace("@", " ").replace(".", " ").replace("_", " ")
    for rule in CLASSIFICATION_RULES:
        if rule.pattern.search(merchant_search_target):
            return ClassificationResult(
                category=rule.category,
                confidence=rule.confidence,
                source=ClassificationSource.RULE,
                matched_rule=rule.name,
            )

    # 3. Fallback to inspecting raw_text if merchant string alone didn't match
    if raw_text:
        raw_search_target = raw_text.replace("@", " ").replace("_", " ")
        for rule in CLASSIFICATION_RULES:
            if rule.pattern.search(raw_search_target):
                # Slightly discount confidence when inferred only from surrounding raw text
                discounted = round(max(0.55, rule.confidence - 0.05), 2)
                return ClassificationResult(
                    category=rule.category,
                    confidence=discounted,
                    source=ClassificationSource.RULE,
                    matched_rule=f"{rule.name}:raw_text",
                )

    return ClassificationResult(
        category=Category.OTHER,
        confidence=0.25,
        source=ClassificationSource.RULE,
        matched_rule="fallback_other",
    )


def _extract_amount_and_currency(text: str) -> tuple[float | None, str]:
    match = _AMOUNT_PATTERN.search(text)
    if not match:
        return None, "INR"

    amt_raw = match.group("amt_prefix") or match.group("amt_suffix")
    curr_raw = (match.group("curr_prefix") or match.group("curr_suffix") or "INR").lower()
    currency = _CURRENCY_MAP.get(curr_raw, "INR")
    amount = float(amt_raw.replace(",", ""))
    return (amount if amount > 0 else None), currency


def _extract_date(text: str) -> dt.date | None:
    iso_match = _DATE_ISO_RE.search(text)
    if iso_match:
        year, month, day = map(int, iso_match.groups())
        try:
            return dt.date(year, month, day)
        except ValueError:
            pass

    mon_match = _DATE_DMY_MON_RE.search(text)
    if mon_match:
        day_s, mon_s, year_s = mon_match.groups()
        year = int(year_s)
        if year < 100:
            year += 2000
        month = _MONTH_ABBR.get(mon_s.lower())
        if month:
            try:
                return dt.date(year, month, int(day_s))
            except ValueError:
                pass

    dmy_match = _DATE_DMY_NUM_RE.search(text)
    if dmy_match:
        first, second, year_s = dmy_match.groups()
        year = int(year_s)
        if year < 100:
            year += 2000
        d, m = int(first), int(second)
        try:
            return dt.date(year, m, d)
        except ValueError:
            # Handle MM/DD/YYYY if DD > 12 wasn't the issue and month/day were swapped
            try:
                return dt.date(year, d, m)
            except ValueError:
                pass

    return None


def _extract_payment_mode(text: str) -> str:
    for mode, pattern in _PAYMENT_MODE_PATTERNS:
        if pattern.search(text):
            return mode
    return "Unknown"


def _extract_merchant(text: str) -> str | None:
    for pattern in _MERCHANT_EXTRACTION_PATTERNS:
        match = pattern.search(text)
        if match:
            candidate = match.group(1).strip(" .,:;-")
            if not candidate:
                continue
            # Ignore false positives like "A/c XX1234" or pure numbers
            if re.match(r"^(?:a/c|acct|account|xx\d+|\d+)$", candidate, re.IGNORECASE):
                continue
            if "@" in candidate:
                return _clean_upi_handle_to_merchant(candidate)
            return " ".join(candidate.split())

    # Fallback: check for a bare UPI handle anywhere in the alert
    upi_match = _UPI_HANDLE_RE.search(text)
    if upi_match:
        return _clean_upi_handle_to_merchant(upi_match.group(1))

    return None


def parse_raw_alert(
    raw_text: str,
    *,
    default_date: dt.date | None = None,
) -> ExtractedExpenseFields:
    """Deterministically extract structured expense fields from an SMS/UPI/bank alert."""
    cleaned_text = " ".join(raw_text.strip().split())
    amount, currency = _extract_amount_and_currency(cleaned_text)
    parsed_date = _extract_date(cleaned_text) or default_date
    payment_mode = _extract_payment_mode(cleaned_text)
    merchant = _extract_merchant(cleaned_text)

    return ExtractedExpenseFields(
        merchant=merchant,
        amount=amount,
        currency=currency,
        date=parsed_date,
        payment_mode=payment_mode,
        raw_text=raw_text.strip(),
    )


def parse_csv_row(
    row: str | Mapping[str, str],
    *,
    default_date: dt.date | None = None,
) -> ExtractedExpenseFields:
    """Extract structured expense fields from a CSV line or DictReader mapping."""
    if isinstance(row, Mapping):
        lowered = {str(k).strip().lower(): (str(v).strip() if v is not None else "") for k, v in row.items()}
        merchant = (
            lowered.get("merchant")
            or lowered.get("description")
            or lowered.get("narration")
            or lowered.get("payee")
            or None
        )
        raw_amount = lowered.get("amount") or lowered.get("debit") or lowered.get("value") or ""
        amount, inferred_currency = _extract_amount_and_currency(raw_amount)
        if amount is None and raw_amount:
            try:
                parsed = float(raw_amount.replace(",", ""))
                if parsed > 0:
                    amount = parsed
            except ValueError:
                amount = None

        currency = (lowered.get("currency") or inferred_currency or "INR").upper()
        date_str = lowered.get("date") or lowered.get("txn_date") or lowered.get("transaction_date") or ""
        parsed_date = _extract_date(date_str) if date_str else None
        if parsed_date is None:
            parsed_date = default_date

        raw_mode = lowered.get("payment_mode") or lowered.get("mode") or lowered.get("method") or ""
        payment_mode = _extract_payment_mode(raw_mode) if raw_mode else "Unknown"
        if payment_mode == "Unknown" and raw_mode:
            payment_mode = raw_mode

        raw_repr = ", ".join(f"{k}={v}" for k, v in lowered.items() if v)
        return ExtractedExpenseFields(
            merchant=merchant,
            amount=amount,
            currency=currency,
            date=parsed_date,
            payment_mode=payment_mode,
            raw_text=raw_repr,
        )

    # String CSV row: parse columns via csv.reader
    reader = csv.reader(io.StringIO(row.strip()))
    cols = [c.strip() for c in next(reader, [])]
    if len(cols) < 2:
        raise ValueError(f"CSV row must contain at least 2 columns, got: {row!r}")

    parsed_date: dt.date | None = None
    amount: float | None = None
    currency = "INR"
    payment_mode = "Unknown"
    merchant: str | None = None

    for col in cols:
        if not col:
            continue
        if parsed_date is None:
            maybe_date = _extract_date(col)
            if maybe_date is not None:
                parsed_date = maybe_date
                continue
        if amount is None:
            maybe_amt, maybe_curr = _extract_amount_and_currency(col)
            if maybe_amt is not None:
                amount = maybe_amt
                currency = maybe_curr
                continue
            try:
                numeric = float(col.replace(",", ""))
                if numeric > 0:
                    amount = numeric
                    continue
            except ValueError:
                pass
        if col.upper() in {"INR", "USD", "EUR", "GBP"}:
            currency = col.upper()
            continue
        detected_mode = _extract_payment_mode(col)
        if payment_mode == "Unknown" and detected_mode != "Unknown":
            payment_mode = detected_mode
            continue
        if merchant is None:
            merchant = col

    return ExtractedExpenseFields(
        merchant=merchant,
        amount=amount,
        currency=currency,
        date=parsed_date or default_date,
        payment_mode=payment_mode,
        raw_text=row.strip(),
    )


def build_expense_from_raw(
    raw_input: str | Mapping[str, str],
    *,
    db: ExpenseDB | None = None,
    overrides: Mapping[str, Category] | None = None,
    default_date: dt.date | None = None,
    is_csv: bool = False,
) -> ExpenseCreate:
    """Extract fields and classify a raw alert or CSV row into an ExpenseCreate model."""
    extracted = (
        parse_csv_row(raw_input, default_date=default_date)
        if (is_csv or isinstance(raw_input, Mapping))
        else parse_raw_alert(raw_input, default_date=default_date)
    )

    if extracted.amount is None:
        raise ValueError(f"Could not extract a positive amount from input: {raw_input!r}")

    merchant = extracted.merchant or "Unknown Merchant"
    txn_date = extracted.date or default_date or dt.date.today()

    classification = classify_expense(
        merchant=merchant,
        raw_text=extracted.raw_text,
        overrides=overrides,
        db=db,
    )

    return ExpenseCreate(
        merchant=merchant,
        amount=extracted.amount,
        currency=extracted.currency,
        category=classification.category,
        date=txn_date,
        payment_mode=extracted.payment_mode,
        raw_text=extracted.raw_text,
        classification_source=classification.source,
        confidence=classification.confidence,
    )
