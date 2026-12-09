"""Regression checks for the empirical Copom dashboard."""

import pytest
from langchain_core.documents import Document

from lastro_ai.core import copom_analytics


def test_decision_preserves_exact_change():
    """Preserve the official change and the Portuguese unit."""
    assert copom_analytics._decision_from_change(1.0) == "Elevar 1,00 p.p."
    assert copom_analytics._decision_from_change(-0.75) == "Reduzir 0,75 p.p."


def test_missing_minutes_do_not_change_official_decision():
    """Compute changes from the official series even if a PDF is absent."""
    pages = [
        Document(
            page_content=(
                "O Copom decidiu elevar a taxa Selic para 14,25% a.a."
            ),
            metadata={
                "document_type": "ata_copom",
                "meeting_number": 269,
                "page": 4,
                "reference_date": "2025-03-19",
                "source": "https://www.bcb.gov.br/content/copom/file.pdf",
            },
        )
    ]
    rates = [
        {"meeting_number": 268, "selic": 13.25},
        {"meeting_number": 269, "selic": 14.25},
    ]
    analyses = copom_analytics.build_copom_analyses(pages, rates)
    assert analyses[0]["decision"] == "Elevar 1,00 p.p."
    assert analyses[0]["selic"] == 14.25
    assert analyses[0]["document_rate"] == 14.25
    assert analyses[0]["vocabulary"]["selic"] == 1


@pytest.mark.parametrize(
    ("text", "weights", "label"),
    [
        ("Riscos e inflação apareceram no debate.", (0, 0), "neutro"),
        ("O Copom observou INFLAÇÃO\nACIMA DA META.", (2, 0), "hawkish"),
        ("Houve queda da inflação.", (0, 2), "dovish"),
        ("Não houve pressões inflacionárias.", (0, 0), "neutro"),
        (
            "Houve pressões inflacionárias mais persistentes.",
            (2, 0),
            "hawkish",
        ),
        ("Interrupção no ciclo de elevação de juros.", (0, 3), "dovish"),
        (
            "O Copom decidiu, por unanimidade, reduzir a taxa básica "
            "de juros.",
            (0, 3),
            "dovish",
        ),
    ],
)
def test_scores_expressions_instead_of_isolated_words(text, weights, label):
    """Count specific phrases once and disregard direct negation.

    Args:
        text: Excerpt covering a lexical matching case.
        weights: Expected aggregate hawkish and dovish weights.
        label: Expected classification under the packaged thresholds.
    """
    page = Document(
        page_content=text,
        metadata={
            "document_type": "ata_copom",
            "meeting_number": 1,
            "page": 1,
            "reference_date": "2000-01-01",
            "source": "https://www.bcb.gov.br/ata.pdf",
        },
    )
    row = copom_analytics.build_copom_analyses([page], [])[0]
    assert (row["hawkish_hits"], row["dovish_hits"]) == weights
    assert row["sentiment_label"] == label
    if "inflação" in text.casefold():
        assert row["vocabulary"]["inflação"] == 1


@pytest.mark.parametrize(
    ("threshold", "hawkish", "neutral", "message"),
    [
        ("nan", "3", '["selic"]', "Limiar neutro"),
        ("0.12", "true", '["selic"]', "Peso inválido"),
        ("0.12", "3", '["ciclo de aperto"]', "Termo inválido ou repetido"),
    ],
)
def test_rejects_invalid_lexicon(threshold, hawkish, neutral, message):
    """Fail explicitly when a lexicon edit would make scoring ambiguous.

    Args:
        threshold: TOML literal for the neutral threshold.
        hawkish: TOML literal for a hawkish weight.
        neutral: TOML list of neutral terms.
        message: Expected explanation of the configuration error.
    """
    source = (
        f"[scoring]\nneutral_threshold = {threshold}\n"
        f'[hawkish]\n"ciclo de aperto" = {hawkish}\n'
        '[dovish]\n"queda da inflação" = 2\n'
        f"[neutral]\nterms = {neutral}\n"
    )
    with pytest.raises(ValueError, match=message):
        copom_analytics.load_copom_lexicon(source.encode("utf-8"))
