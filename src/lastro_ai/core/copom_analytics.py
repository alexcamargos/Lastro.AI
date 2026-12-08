"""Analyze normalized minutes against the official Selic target history."""

import re
from collections import Counter, defaultdict
from decimal import Decimal
from typing import Any

from langchain_core.documents import Document

HAWKISH_TERMS = {
    "inflação": 2,
    "expectativas": 2,
    "desancoragem": 4,
    "cautela": 2,
    "contracionista": 3,
    "aperto": 3,
    "elevação": 3,
    "riscos": 2,
    "incerteza": 2,
    "incertezas": 2,
    "resiliência": 2,
    "resiliente": 2,
    "hiato": 1,
    "fiscal": 2,
    "pressões": 2,
    "convergência": 2,
    "meta": 1,
    "vigilante": 3,
}
DOVISH_TERMS = {
    "desinflação": 4,
    "desaceleração": 3,
    "moderação": 3,
    "ociosidade": 3,
    "queda": 2,
    "redução": 3,
    "flexibilização": 4,
    "corte": 3,
    "cortes": 3,
    "acomodação": 2,
    "recuo": 2,
    "arrefecimento": 3,
}
NEUTRAL_TERMS = {
    "balanço de riscos",
    "política monetária",
    "selic",
    "atividade econômica",
    "mercado de trabalho",
    "crédito",
    "câmbio",
    "commodities",
    "unanimidade",
    "próxima reunião",
}
GUIDANCE = (
    "próxima reunião",
    "passos futuros",
    "calibração",
    "magnitude",
    "serenidade",
    "cautela",
    "vigilante",
)
_DECISION = re.compile(
    r"\bdecidi(?:u|ram)\b.{0,140}?"
    r"(?:taxa\s+b[áa]sica(?:\s+de\s+juros)?|selic)"
    r".{0,100}?\b(\d{1,2},\d{1,2})\s*%\s*a\s*\.\s*a\s*\.",
    re.I,
)


def _decision_from_change(change: float | Decimal | None) -> str:
    """Format the exact official change with its unit.

    Args:
        change: Difference in percentage points.

    Returns:
        Human-readable decision.
    """
    if change is None:
        return "Sem comparação"
    if change == 0:
        return "Manter taxa"
    amount = f"{abs(change):.2f}".replace(".", ",")
    return f"{'Elevar' if change > 0 else 'Reduzir'} {amount} p.p."


def _matching_sentences(text: str, patterns: tuple[str, ...]) -> str:
    """Select closing passages containing the requested signals.

    Args:
        text: Complete normalized minutes.
        patterns: Case-insensitive terms to identify.

    Returns:
        At most two matching sentences.
    """
    sentences = re.split(r"(?<!\ba\.)(?<=[.!?])\s+(?=[A-ZÀ-Ú])", text)
    matches = [
        sentence
        for sentence in sentences
        if any(term in sentence.casefold() for term in patterns)
    ]
    return " ".join(matches[-2:])[:900] if matches else "Trecho indisponível."


def _vocabulary(text: str) -> dict[str, int]:
    """Count monitored whole words and phrases in one copy of the minutes.

    Args:
        text: Normalized body with no overlapping chunks.

    Returns:
        Nonzero occurrences per monitored expression.
    """
    weighted = set(HAWKISH_TERMS) | set(DOVISH_TERMS) | NEUTRAL_TERMS
    return {
        term: count
        for term in sorted(weighted)
        if (
            count := len(
                re.findall(r"\b" + re.escape(term) + r"\b", text.casefold())
            )
        )
    }


def build_copom_analyses(
    pages: list[Document],
    rates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join normalized minutes and actual rate targets by meeting number.

    Args:
        pages: Published physical document pages.
        rates: Official rate history with meeting numbers and Selic targets.

    Returns:
        Dashboard metrics ordered by meeting number.
    """
    grouped: defaultdict[int, dict[int, Document]] = defaultdict(dict)
    for page in pages:
        meta = page.metadata
        if meta.get("document_type") == "ata_copom" and meta.get(
            "meeting_number"
        ):
            grouped[int(meta["meeting_number"])][meta["page"]] = page
    history = {
        row["meeting_number"]: Decimal(str(row["selic"])) for row in rates
    }
    analyses = []
    for meeting, selected in sorted(grouped.items()):
        ordered = [selected[key] for key in sorted(selected)]
        meta = ordered[0].metadata
        text = re.sub(
            r"\s+", " ", " ".join(page.page_content for page in ordered)
        ).strip()
        rate = history.get(meeting)
        previous = history.get(meeting - 1)
        change = (
            rate - previous
            if rate is not None and previous is not None
            else None
        )
        found = _DECISION.findall(text)
        document_rate = float(found[-1].replace(",", ".")) if found else None
        vocabulary = _vocabulary(text)
        hawkish = sum(
            count * HAWKISH_TERMS.get(term, 0)
            for term, count in vocabulary.items()
        )
        dovish = sum(
            count * DOVISH_TERMS.get(term, 0)
            for term, count in vocabulary.items()
        )
        score = (hawkish - dovish) / max(hawkish + dovish, 1)
        label = (
            "hawkish"
            if score >= 0.12
            else ("dovish" if score <= -0.12 else "neutro")
        )
        analyses.append(
            {
                "meeting_number": meeting,
                "reference_date": meta["reference_date"],
                "source": meta["source"],
                "pages": len(ordered),
                "selic": float(rate) if rate is not None else None,
                "document_rate": document_rate,
                "selic_change": float(change) if change is not None else None,
                "decision": _decision_from_change(change),
                "sentiment_score": round(score, 3),
                "sentiment_label": label,
                "hawkish_hits": hawkish,
                "dovish_hits": dovish,
                "forward_guidance": _matching_sentences(text, GUIDANCE),
                "risk_balance": _matching_sentences(
                    text, ("balanço de riscos",)
                ),
                "vocabulary": vocabulary,
            }
        )
    return analyses


def vocabulary_summary(analyses: list[dict]) -> list[dict]:
    """Aggregate monitored terms by raw count and meeting coverage.

    Args:
        analyses: Per-meeting results.

    Returns:
        Term counts and their lexical classifications.
    """
    totals: Counter[str] = Counter()
    meetings: Counter[str] = Counter()
    for row in analyses:
        vocab = row["vocabulary"]
        totals.update(vocab)
        meetings.update(vocab.keys())
    return [
        {
            "termo": term,
            "classe": "hawkish"
            if term in HAWKISH_TERMS
            else ("dovish" if term in DOVISH_TERMS else "neutro"),
            "ocorrencias": count,
            "atas": meetings[term],
        }
        for term, count in totals.most_common(50)
    ]


def audit_rows(analyses: list[dict]) -> list[dict]:
    """Compare extracted rates against the official history.

    Args:
        analyses: Per-meeting results.

    Returns:
        Comparison rows preserving missing and divergent observations.
    """
    rows = []
    for row in reversed(analyses):
        reported = row["document_rate"]
        official = row["selic"]
        if official is None or reported is None:
            result = "Sem comparação"
        else:
            result = "Confere" if official == reported else "Divergência"
        rows.append(
            {
                "Reunião": row["meeting_number"],
                "Referência": row["reference_date"],
                "Meta oficial (%)": official,
                "Extração da ata (%)": reported,
                "Decisão oficial": row["decision"],
                "Conferência": result,
            }
        )
    return rows
