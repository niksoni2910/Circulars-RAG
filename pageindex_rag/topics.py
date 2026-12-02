"""Topic labels and search terms for NPCI circular routing."""

import re
from typing import Dict, Iterable, List, Optional, Tuple


UPI_TOPIC_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "Mandate & recurring payments": (
        "mandate", "mandates", "autopay", "auto pay", "recurring",
        "single block multiple debits", "sbmd", "one time mandate", "deemed debit",
    ),
    "Reconciliation & disputes": (
        "dispute", "disputes", "chargeback", "reconciliation", "refund",
        "complaint", "complaints", "udir", "rrn", "response code", "timed out",
    ),
    "Authentication & security": (
        "authentication", "authentic", "2fa", "upi pin", "biometric",
        "aadhaar otp", "security", "fraud", "safeguarding user information",
    ),
    "Merchant acceptance & QR": (
        "merchant", "merchants", "mcc", "qr code", "bharat qr", "acquiring",
        "p2m", "p2pm",
    ),
    "Onboarding & participants": (
        "onboarding", "on boarding", "member bank", "psp", "tpap", "participant",
    ),
    "Settlement & clearing": (
        "settlement", "clearing", "cutover", "urcs", "settlement cycle",
        "good faith adjustment",
    ),
    "Routing & availability": (
        "routing", "response time", "availability", "uptime", "failover",
        "technical decline", "system performance", "timeout",
    ),
    "International & cross-border": (
        "international", "cross border", "upi global", "foreign inward remittance",
        "fir through upi", "nre",
    ),
    "Limits & transaction categories": (
        "limit", "limits", "volume cap", "transaction category",
        "transaction categories", "p2p", "p2m", "p2pm",
    ),
    "Credit on UPI": ("credit", "credit line", "credit account", "credit card", "pre sanctioned"),
    "UPI Lite, Circle & 123Pay": (
        "upi lite", "upi circle", "123pay", "feature phone", "auto top up",
        "upi help",
    ),
    "APIs & technical standards": (
        "api", "apis", "sdk", "technical specification", "common library",
        "tran id", "raw data", "procedural guideline",
    ),
    "Cash withdrawal & deposits": (
        "cash withdrawal", "cash deposit", "atm", "iccw", "microatm", "cash recycler",
    ),
    "Branding & customer experience": (
        "bhim", "branding", "brand guideline", "usability", "user experience",
        "customer experience", "merchant checkout",
    ),
    "CBDC & interoperability": ("cbdc", "digital rupee"),
}

RUPAY_TOPIC_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "RuPay card products & variants": (
        "debit card", "debit cards", "credit card", "credit cards", "platinum",
        "select card", "select cards", "pmjdy card", "pmjdy cards",
        "prepaid card", "prepaid cards", "super premium", "card variant",
    ),
    "RuPay merchant acceptance & terminals": (
        "merchant", "point of sale", "pos", "terminal", "acceptance", "acquiring",
    ),
    "RuPay fees, interchange & surcharges": (
        "fee", "fees", "interchange", "surcharge", "switching charge",
        "switching fee", "switching fees", "mdr",
    ),
    "RuPay settlement & clearing": (
        "settlement", "clearing", "reconciliation", "calendar days", "settlement cycle",
    ),
    "RuPay insurance & cardholder benefits": (
        "insurance", "benefit", "lounge", "claim process", "premium", "pmjdy",
        "reward", "cardholder benefit",
    ),
    "RuPay disputes, chargebacks & arbitration": (
        "dispute", "chargeback", "arbitration", "claims process", "complaint",
        "nrp", "prd",
    ),
    "RuPay card issuance & manufacturing": (
        "card manufacturing", "personalization", "personalisation", "card bureau",
        "card issuance", "card production",
    ),
    "RuPay security & fraud prevention": (
        "fraud", "security", "authentication", "unauthorized", "unauthorised",
        "risk management",
    ),
    "RuPay card servicing & operations": (
        "reset password", "password reset", "card activation", "pin generation",
        "card blocking", "hotlisting", "replacement card",
    ),
    "RuPay international & cross-border": (
        "international", "cross border", "cross-border", "global", "forex",
        "foreign currency",
    ),
    "RuPay specifications & certification": (
        "emv", "kernel", "applet", "type approval", "certification", "technical specification",
        "terminal vendor",
    ),
    "RuPay on UPI & tokenization": (
        "on upi", "upi integration", "tokenization", "tokenisation",
        "tokenized", "tokenised",
    ),
    "RuPay ATM & cash access": (
        "atm", "cash withdrawal", "cash access", "cash deposit",
    ),
    "RuPay compliance & member requirements": (
        "compliance", "self attestation", "participant", "member requirement",
        "product compliance",
    ),
}

TOPIC_KEYWORDS = {**UPI_TOPIC_KEYWORDS, **RUPAY_TOPIC_KEYWORDS}
_TOPIC_ORDER = {topic: index for index, topic in enumerate(TOPIC_KEYWORDS)}


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def normalize_product(product: str) -> str:
    """Validate and normalize a supported NPCI product name."""
    normalized = _normalize(product)
    if normalized in {"upi", "rupay", "ru pay"}:
        return "rupay" if normalized in {"rupay", "ru pay"} else "upi"
    raise ValueError(f"Unsupported NPCI circular product: {product!r}")


def infer_product(value: str) -> str:
    """Infer RuPay from its dedicated folder or a RuPay-prefixed filename."""
    parts = re.split(r"[/\\]", value.strip())
    if any(_normalize(part) in {"rupay", "ru pay"} for part in parts[:-1]):
        return "rupay"
    if re.match(r"^\s*ru\s*pay(?:\b|[_ -])", parts[-1], re.IGNORECASE):
        return "rupay"
    return "upi"


def classify_topics(*texts: str, product: str = "upi") -> List[str]:
    """Classify a circular with product-specific rules and a matching fallback."""
    product = normalize_product(product)
    topic_keywords = RUPAY_TOPIC_KEYWORDS if product == "rupay" else UPI_TOPIC_KEYWORDS
    normalized = f" {_normalize(' '.join(texts))} "
    matched = [
        topic
        for topic, keywords in topic_keywords.items()
        if any(f" {_normalize(keyword)} " in normalized for keyword in keywords)
    ]
    return matched or [f"General {product.upper()}"]


def topic_search_terms(topics: Iterable[str]) -> List[str]:
    """Return canonical topic names and their aliases for lexical routing."""
    terms = []
    for topic in topics:
        terms.append(topic)
        terms.extend(TOPIC_KEYWORDS.get(topic, ()))
    return terms


def sort_topics(topics: Iterable[str]) -> List[str]:
    """Keep inferred and explicitly supplied labels in a stable order."""
    return sorted(
        set(topics),
        key=lambda topic: (_TOPIC_ORDER.get(topic, len(_TOPIC_ORDER)), topic.lower()),
    )
