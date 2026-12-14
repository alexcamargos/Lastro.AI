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


@pytest.mark.parametrize(
    ("paragraph", "prior_rate", "rate", "label", "has_excerpt"),
    [
        (
            "Em se confirmando o cenário, os membros do Comitê, "
            "unanimemente, anteveem redução de mesma magnitude nas "
            "próximas reuniões.",
            12.75,
            12.25,
            "Sinal de corte",
            True,
        ),
        (
            "O Comitê reforçou que não hesitará em elevar a taxa de "
            "juros caso a inflação se afaste da meta.",
            10.5,
            10.5,
            "Possibilidade de alta",
            True,
        ),
        (
            "Para a próxima reunião, o Comitê antevê outro ajuste "
            "da mesma magnitude.",
            13.25,
            14.25,
            "Sinal de alta",
            True,
        ),
        (
            "Para a próxima reunião, o Comitê antevê outro ajuste "
            "da mesma magnitude.",
            None,
            14.25,
            "Direção não identificada",
            False,
        ),
        (
            "O Comitê avalia que a magnitude do ciclo de calibração "
            "será ajustada à luz da evolução do cenário.",
            14.25,
            14.0,
            "Sem direção explícita",
            True,
        ),
        (
            "Todos os membros concordaram que uma política mais cautelosa "
            "e sem indicações futuras sobre os próximos movimentos seria "
            "mais apropriada.",
            10.75,
            10.5,
            "Sem direção explícita",
            True,
        ),
        (
            "O Comite preferiu acompanhar o cenário sem conferir indicação "
            "futura de seus próximos passos.",
            10.5,
            10.75,
            "Sem direção explícita",
            True,
        ),
        (
            "Na reunião anterior, alguns membros sugeriram uma comunicação "
            "sem indicações futuras sobre os próximos movimentos.",
            10.75,
            10.5,
            "Direção não identificada",
            False,
        ),
        (
            "O Comitê antecipa uma interrupção no ciclo de alta de juros "
            "caso o cenário se confirme.",
            14.75,
            15.0,
            "Sinal de pausa nas altas",
            True,
        ),
        (
            "O Fed anunciou que não hesitará em elevar a taxa de juros "
            "diante de novos riscos.",
            14.0,
            14.25,
            "Direção não identificada",
            False,
        ),
        (
            "O Copom decidiu reduzir a taxa básica de juros. A ata anterior "
            "antecipava redução de mesma magnitude nas próximas reuniões.",
            14.25,
            14.0,
            "Direção não identificada",
            False,
        ),
    ],
)
def test_guidance_uses_domestic_forward_evidence(
    paragraph, prior_rate, rate, label, has_excerpt
):
    """Separate the official decision from evidence about the next steps.

    Args:
        paragraph: Text from the policy section.
        prior_rate: Official target before the meeting, if published.
        rate: Official target after the meeting.
        label: Expected direction of the signal.
        has_excerpt: Whether the policy section supports the result.
    """
    page = Document(
        page_content=(
            "A) Cenário externo\n"
            "O Comitê antevê elevar a taxa diante da pressão inflacionária.\n"
            "D) Decisão de política monetária\n"
            f"17. {paragraph}"
        ),
        metadata={
            "document_type": "ata_copom",
            "meeting_number": 2,
            "page": 5,
            "reference_date": "2020-02-01",
            "source": "https://www.bcb.gov.br/ata.pdf",
        },
    )
    rates = [{"meeting_number": 2, "selic": rate}]
    if prior_rate is not None:
        rates.insert(0, {"meeting_number": 1, "selic": prior_rate})
    row = copom_analytics.build_copom_analyses([page], rates)[0]
    assert row["guidance_label"] == label
    expected_excerpts = [(paragraph, 5)] if has_excerpt else []
    assert row["guidance_excerpts"] == expected_excerpts


@pytest.mark.parametrize(
    ("context", "guidance", "direction", "label"),
    [
        (
            "A política monetária contracionista continua necessária.",
            "O Comitê antevê redução de mesma magnitude nas próximas "
            "reuniões.",
            -1,
            "dovish",
        ),
        (
            "A política monetária contracionista continua necessária.",
            "O Comitê antevê reduzir a taxa Selic na próxima reunião. "
            "O Comitê não hesitará em elevar a taxa de juros se necessário.",
            0,
            "hawkish",
        ),
        (
            "A política monetária contracionista continua necessária.",
            "O Copom decidiu reduzir a taxa básica de juros em 0,25 p.p.",
            0,
            "hawkish",
        ),
        (
            "O cenário demanda uma política monetária mais contracionista.",
            "Todos os membros concordaram que uma política mais "
            "contracionista e sem indicações futuras sobre os próximos "
            "movimentos seria mais apropriada.",
            0,
            "hawkish",
        ),
        (
            "Houve queda da inflação.",
            "O Comitê antevê redução da taxa na próxima reunião.",
            -1,
            "dovish",
        ),
        (
            "Houve queda da inflação.",
            "O Comitê reforçou que não hesitará em elevar a taxa de "
            "juros caso a inflação se afaste da meta.",
            1,
            "hawkish",
        ),
    ],
)
def test_tone_prioritizes_unambiguous_forward_guidance(
    context, guidance, direction, label
):
    """Separate the level of the policy rate from a new directional signal.

    Args:
        context: Repeated terms driving the lexical score.
        guidance: Passage about current or future policy.
        direction: Expected guidance influence, or zero for lexical fallback.
        label: Expected final tone.
    """
    lexicon = copom_analytics.load_copom_lexicon()
    page = Document(
        page_content=(
            "A) Cenário econômico\n"
            f"{context} {context} {context} {context}\n"
            "D) Decisão de política monetária\n"
            f"17. {guidance}"
        ),
        metadata={
            "document_type": "ata_copom",
            "meeting_number": 2,
            "page": 5,
            "reference_date": "2020-02-01",
            "source": "https://www.bcb.gov.br/ata.pdf",
        },
    )
    rates = [
        {"meeting_number": 1, "selic": 12.75},
        {"meeting_number": 2, "selic": 12.25},
    ]
    row = copom_analytics.build_copom_analyses([page], rates, lexicon)[0]

    lexical = row["lexical_sentiment_score"]
    assert lexical == pytest.approx(
        (row["hawkish_hits"] - row["dovish_hits"])
        / (row["hawkish_hits"] + row["dovish_hits"]),
        abs=0.0005,
    )
    assert row["sentiment_label"] == label
    assert row["decision"] == "Reduzir 0,50 p.p."
    if direction == -1:
        assert row["guidance_label"] == "Sinal de corte"
        assert row["sentiment_score"] == min(
            lexical, -lexicon.neutral_threshold
        )
    elif direction == 1:
        assert row["guidance_label"] == "Possibilidade de alta"
        assert row["sentiment_score"] == lexicon.neutral_threshold
    else:
        assert row["sentiment_score"] == lexical
