"""Topic labels and search terms for NPCI circular routing."""

import re
from typing import Dict, Iterable, List, Tuple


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

# Topics whose guide is too long for one prompt are split into subtopics, one more
# level of agents.md guides. The last subtopic of each has no keywords: it takes the
# circulars that match none of the others. Labels are unique across topics.
SUBTOPIC_KEYWORDS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "RuPay insurance & cardholder benefits": {
        "Insurance program circulars": (
            "insurance program", "insurance programme", "insurer", "closure of rupay insurance",
            "covid insurance",
        ),
        "Insurance claims process (Annexure A)": ("claims process", "claim process", "annexure a"),
        "Insurance FAQs and benefit tables (Annexure B)": ("frequently asked questions", "faq", "annexure b"),
        "Insurance claim and declaration forms (Annexures C and D)": (
            "claim form", "declaration form", "annexure c", "annexure d",
        ),
        "Lounge access and other card benefits": ("lounge", "benefit", "reward", "cashback", "offer"),
        "Other insurance and benefit circulars": (),
    },
    "Reconciliation & disputes": {
        "Chargebacks, dispute rules and arbitration": (
            "chargeback", "chargebacks", "dispute", "disputes", "arbitration", "nrp", "prd", "tcc",
            "good faith", "adjustment", "adjustments", "tat", "turnaround",
        ),
        "Complaints and UDIR (UPI Help)": (
            "complaint", "complaints", "udir", "upi help", "odr", "myupi", "grievance",
        ),
        "Reconciliation, declines and deemed transactions": (
            "reconciliation", "declined", "timed out", "deemed", "response code", "response codes", "rrn",
            "retrieval reference number", "account statement", "narration",
        ),
        "Refunds, returns and reversals": ("refund", "refunds", "return", "returns", "reversal", "rrc"),
        "Penalties and compliance": ("penalty", "penalties", "non compliance", "waiver", "interchange"),
        "Other reconciliation and dispute circulars": (),
    },
    "RuPay compliance & member requirements": {
        "Self-attestation and product compliance (RuPay)": ("self attestation", "pcomp", "product compliance"),
        "Security, PCI and fraud controls": ("pci", "macing", "encryption", "security", "hashing", "fraud", "3ds"),
        "Contactless, offline, NCMC and e-commerce rules": ("contactless", "offline", "ncmc", "ecommerce", "tokenization", "e mandate"),
        "Fees, GST, reporting and data submission": ("fee", "gst", "report", "on us data", "invoice"),
        "Insurance declarations and programme compliance": ("insurance", "declaration"),
        "Other compliance circulars": (),
    },
    "Limits & transaction categories": {
        "Merchant category (MCC), P2M and P2PM limits": ("mcc", "p2pm", "p2m", "merchant", "specific categories"),
        "Per-transaction and person-to-person limits": ("per transaction", "p2p", "transaction limit"),
        "AutoPay, mandate and block limits": ("autopay", "mandate", "single block", "recurring"),
        "Lite, Circle, biometric and small-value limits": ("upi lite", "upi circle", "123pay", "biometric", "small value"),
        "International, credit and CBDC limits": ("international", "upi global", "nre", "credit", "cbdc"),
        "API usage caps, volume caps and declines": ("api", "volume cap", "market share", "declines", "balance inquiry"),
        "Other limit circulars": (),
    },
    "APIs & technical standards": {
        "UPI IDs, number mapper and app onboarding": ("upi id", "numeric", "mapper", "deactivation"),
        "Transaction IDs, response codes and timeouts": ("tran id", "rrn", "response code", "timed out", "declines", "response time", "check transaction"),
        "Mandate, Lite and new payment features": ("mandate", "autopay", "lite", "tap pay", "features", "plug in"),
        "Dispute, settlement and URCS systems": ("urcs", "dispute", "settlement", "udir", "reconciliation", "chargeback"),
        "SDK, PSP integration and app behaviour": ("sdk", "psp", "intent", "common library", "multiple bank", "integration"),
        "Other technical circulars": (),
    },
    "RuPay disputes, chargebacks & arbitration": {
        "Chargeback, pre-arbitration and arbitration rules": ("chargeback", "arbitration", "nrp", "prd", "dispute"),
        "Presentment, clearing and unsettled transactions": ("presentment", "clearing", "settlement", "rgcs"),
        "Insurance claim processes and claim forms": ("claims process", "claim form", "declaration"),
        "Insurance programmes and FAQs filed with disputes": ("insurance program", "frequently asked questions"),
        "Other dispute circulars": (),
    },
    "Merchant acceptance & QR": {
        "Merchant onboarding and acquiring": ("onboarding", "on boarding", "acquiring", "acquirer", "acquisition"),
        "Merchant categories (MCC) and merchant limits": ("mcc", "limit", "p2pm", "category"),
        "QR, branding and acceptance modes": ("qr", "brand", "tap pay", "interoperability", "plug in"),
        "P2M disputes, deemed approvals and settlement": ("dispute", "deemed", "chargeback", "settlement", "nrp"),
        "Merchant incentive and promotion schemes": ("incentive", "cashback", "scheme", "saksham"),
        "Other merchant circulars": (),
    },
    "RuPay card products & variants": {
        "Debit Platinum and Select card programmes": ("debit platinum", "debit select", "card program"),
        "PMJDY card issuance and renewal": ("pmjdy",),
        "Contactless, prepaid and mobility cards": ("contactless", "prepaid", "ncmc", "qsparc"),
        "Credit card features": ("credit card",),
        "Lounge access programmes": ("lounge",),
        "Insurance documents by card variant": ("insurance", "claim", "declaration"),
        "Other card product circulars": (),
    },
    "Onboarding & participants": {
        "PSP, TPAP and multi-bank models": ("psp", "tpap", "multi bank", "multiple bank", "third party"),
        "Member self-attestation and adherence": ("self attestation", "adherence", "compliance"),
        "Customer onboarding and UPI IDs": ("customer onboarding", "upi id", "upi number", "aadhaar"),
        "Acquirer and merchant onboarding": ("merchant", "acquirer", "acquiring"),
        "Other participant circulars": (),
    },
}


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


def topic_subtopics(topic: str) -> List[str]:
    """Subtopic labels of a split topic in guide order, or [] for a topic that is not split."""
    return list(SUBTOPIC_KEYWORDS.get(topic, {}))


def classify_subtopics(topic: str, *texts: str) -> List[str]:
    """Subtopics of a split topic whose keywords appear in the texts, or its last
    ("Other ...") subtopic; [] for a topic that is not split."""
    labels = SUBTOPIC_KEYWORDS.get(topic)
    if not labels:
        return []
    normalized = f" {_normalize(' '.join(texts))} "
    matched = [
        label for label, keywords in labels.items()
        if keywords and any(f" {_normalize(keyword)} " in normalized for keyword in keywords)
    ]
    return matched or [list(labels)[-1]]


def sort_topics(topics: Iterable[str]) -> List[str]:
    """Keep inferred and explicitly supplied labels in a stable order."""
    return sorted(
        set(topics),
        key=lambda topic: (_TOPIC_ORDER.get(topic, len(_TOPIC_ORDER)), topic.lower()),
    )
