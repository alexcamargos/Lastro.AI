"""Temporal retrieval and evidence regression tests."""

from pathlib import Path

from langchain_core.documents import Document

from lastro_ai import bootstrap
from lastro_ai.agent import core
from lastro_ai.agent.tools import retrieval
from lastro_ai.api.qa import Scope


def _minutes(number: int, edition: str) -> Document:
    """Build a test corpus page for a Copom meeting.

    Args:
        number: Meeting identifier.
        edition: Meeting reference date.

    Returns:
        Corpus fixture for the specified meeting.
    """
    return Document(
        page_content=f"Decisão da reunião {number}",
        metadata={
            "document_id": f"copom-{number}",
            "chunk_id": f"test-{number}",
            "document_type": "ata_copom",
            "meeting_number": number,
            "reference_date": edition,
            "page": 4,
            "source": "https://www.bcb.gov.br/content/copom/atascopom/file.pdf",
        },
    )


def test_latest_scope_is_applied_before_search(mocker):
    """Pass only the latest edition to the search stage.

    Args:
        mocker: Snapshot and score provider patches.
    """
    snapshot = mocker.Mock()
    older = _minutes(268, "2025-01-29")
    newer = _minutes(269, "2025-03-19")
    snapshot.documents = [older, newer]
    snapshot.search.return_value = [newer]
    ranker = mocker.Mock(return_value=[0.1])
    engine = retrieval.Retriever(lambda: snapshot, ranker)
    result = engine.retrieve("O que decidiu a última reunião do Copom?")
    assert [item.reference_date for item in result.evidence] == ["2025-03-19"]
    assert snapshot.search.call_args.kwargs["document_ids"] == {"copom-269"}


def test_latest_report_term_does_not_match_ata_inside_data():
    """Resolve the type in a report-date question."""
    scope = retrieval.resolve_scope("Qual a data do último RPM?")
    assert scope.kinds == ("rpm",)
    assert scope.latest == 1


def test_ungrounded_answer_is_not_published(mocker):
    """Reject unknown evidence IDs even when a model writes an answer.

    Args:
        mocker: Corpus and provider doubles.
    """
    snapshot = mocker.Mock()
    snapshot.documents = [_minutes(269, "2025-03-19")]
    snapshot.search.return_value = snapshot.documents
    engine = retrieval.Retriever(lambda: snapshot, lambda pairs: [1.0])
    model = mocker.Mock(
        return_value='{"claims":[{"text":"Afirmou","evidence":["E2"]}]}'
    )
    agent = core.LastroAgent(engine.retrieve, model, "Instruções de teste.")
    answer = agent.answer("Qual a decisão da reunião 269?")
    assert answer.status == "unsupported"
    assert "Afirmou" not in answer.markdown()


def test_follow_up_reuses_resolved_meeting(mocker):
    """Use the referenced meeting before ranking an elliptical turn.

    Args:
        mocker: Corpus and provider doubles.
    """
    snapshot = mocker.Mock()
    snapshot.documents = [_minutes(269, "2025-03-19")]
    snapshot.search.return_value = snapshot.documents
    engine = retrieval.Retriever(lambda: snapshot, lambda pairs: [1.0])
    model = mocker.Mock(
        return_value='{"claims":[{"text":"Argumento","evidence":["E1"]}]}'
    )
    agent = core.LastroAgent(engine.retrieve, model, "Instruções de teste.")
    assert agent.answer("Qual a decisão da reunião 269?").status == "ok"
    assert agent.answer("E qual foi a justificativa?").status == "ok"
    assert snapshot.search.call_args.kwargs["document_ids"] == {"copom-269"}
    assert agent.answer("E qual foi a justificativa dessa ata?").status == "ok"
    assert snapshot.search.call_args.kwargs["document_ids"] == {"copom-269"}


def test_dashboard_question_uses_pinned_meeting_and_respects_explicit_scope(
    mocker,
):
    """Use the dashboard generation and keep source links across recortes.

    Args:
        mocker: Snapshot, reranker and provider doubles.
    """
    meeting = _minutes(269, "2025-03-19")
    report = Document(
        page_content="Projeções do relatório",
        metadata={
            "document_type": "rpm",
            "document_id": "rpm-2025-06",
            "chunk_id": "rpm-6",
            "reference_date": "2025-06",
            "source": "https://www.bcb.gov.br/relatorio.pdf",
            "page": 6,
        },
    )
    corpus = mocker.patch.object(bootstrap, "corpus").return_value
    snapshot = corpus.snapshot.return_value
    snapshot.documents = [meeting, report]
    snapshot.search.side_effect = [[meeting], [report], [report]]
    mocker.patch.object(bootstrap, "_rank", return_value=[1.0])
    mocker.patch.object(
        bootstrap,
        "_create_generator",
        return_value=lambda messages: (
            '{"claims":[{"text":"Registro do BCB.","evidence":["E1"]}]}'
        ),
    )
    previous = Scope()
    for question, document_id, page in [
        ("Qual foi a decisão?", "copom-269", 4),
        ("O que diz o RPM de junho de 2025?", "rpm-2025-06", 6),
        ("E quais foram os riscos?", "rpm-2025-06", 6),
    ]:
        answer, previous = bootstrap.dashboard_question(
            question, "ollama", previous, 269, "generation"
        )
        assert snapshot.search.call_args.kwargs["document_ids"] == {
            document_id
        }
        assert f"#page={page}" in answer
        corpus.snapshot.assert_called_with(Path("generation"))


def test_comparison_checks_each_edition_before_search(mocker):
    """Honor separate date and type conditions in a comparison.

    Args:
        mocker: Fake corpus snapshot factory.
    """
    snapshot = mocker.Mock()
    snapshot.documents = [
        Document(
            page_content=identity,
            metadata={
                "document_type": kind,
                "document_id": identity,
                "chunk_id": identity,
                "reference_date": date,
                "source": "https://www.bcb.gov.br/arquivo.pdf",
                "page": 6,
            },
        )
        for kind, identity, date in [
            ("rpm", "rpm-2025-06", "2025-06"),
            ("rpm", "rpm-2025-03", "2025-03"),
            ("ri", "ri-2024-12", "2024-12"),
        ]
    ]

    def search(query, k, document_ids):
        """Return the fixture chapters in the selected editions.

        Args:
            query: User question.
            k: Candidate limit.
            document_ids: Allowed fixture editions.

        Returns:
            Filtered candidate passages.
        """
        return [
            doc
            for doc in snapshot.documents
            if doc.metadata["document_id"] in document_ids
        ][:k]

    snapshot.search.side_effect = search
    engine = retrieval.Retriever(lambda: snapshot, lambda pairs: [1.0])
    result = engine.retrieve("Compare o último RPM com o RI de 2024.")
    assert not result.missing
    assert [e.document_id for e in result.evidence] == [
        "rpm-2025-06",
        "ri-2024-12",
    ]
    next_turn = engine.retrieve("E quais foram os riscos?", result.scope)
    assert next_turn.scope == result.scope


def test_missing_edition_skips_the_language_model(mocker):
    """Return a coverage gap without invoking the language model.

    Args:
        mocker: Corpus and provider doubles.
    """
    snapshot = mocker.Mock(documents=[_minutes(269, "2025-03-19")])
    engine = retrieval.Retriever(lambda: snapshot, mocker.Mock())
    provider = mocker.Mock()
    agent = core.LastroAgent(engine.retrieve, provider, "teste")
    result = agent.answer("Compare as reuniões 268 e 269 do Copom.")
    assert result.status == "no_evidence"
    provider.assert_not_called()


def test_numeric_copom_question_keeps_the_decision_paragraph(mocker):
    """Include exact decision evidence missed by the semantic candidates.

    Args:
        mocker: Corpus snapshot with a lower-scored decision passage.
    """
    snapshot = mocker.Mock()
    background = _minutes(269, "2025-03-19")
    decision = Document(
        page_content=(
            "O Copom então decidiu elevar a taxa básica de juros em 1,00 "
            "ponto percentual, para 14,25% a.a."
        ),
        metadata={**background.metadata, "chunk_id": "official-decision"},
    )
    snapshot.documents = [background, decision]
    snapshot.search.return_value = [background]
    engine = retrieval.Retriever(lambda: snapshot, lambda pairs: [0.9, 0.1])
    result = engine.retrieve(
        "Qual foi a meta Selic definida na 269ª reunião do Copom?", k=1
    )
    assert result.evidence[0].text == decision.page_content
