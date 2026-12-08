"""Regression checks for the empirical Copom dashboard."""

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
