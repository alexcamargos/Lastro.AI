"""Regression tests for PDF ingestion and corpus publication."""

from pathlib import Path

import numpy as np
import pytest
from langchain_core.documents import Document
from requests.exceptions import ChunkedEncodingError

from lastro_ai.core import embedding, ingestion


def test_interrupted_download_leaves_no_published_pdf(tmp_path, mocker):
    """Check that a failed transfer leaves the destination absent.

    Args:
        tmp_path: Isolated destination for the transfer.
        mocker: HTTP transport patch.
    """
    response = mocker.MagicMock()
    response.__enter__.return_value = response

    def interrupted():
        """Yield a partial PDF and report the network interruption.

        Yields:
            The beginning of the response stream.

        Raises:
            ChunkedEncodingError: Simulated interruption.
        """
        yield b"%PDF-1.7"
        raise ChunkedEncodingError("interrupted")

    response.iter_content.return_value = interrupted()
    mocker.patch.object(ingestion.requests, "get", return_value=response)
    destination = tmp_path / "rpm202503p.pdf"
    url = (
        "https://www.bcb.gov.br/content/ri/relatorioinflacao/"
        "202503/rpm202503p.pdf"
    )
    with pytest.raises(ChunkedEncodingError):
        ingestion.download_report(url, destination)
    assert list(tmp_path.iterdir()) == []


def test_failed_index_write_preserves_previous_generation(tmp_path, mocker):
    """Keep serving the existing version when publication is interrupted.

    Args:
        tmp_path: Isolated processed corpus directory.
        mocker: Model and interrupted writer patches.
    """
    model = mocker.patch.object(embedding, "st").return_value
    model.encode.return_value = np.asarray([[0.3, 0.9]], dtype="float32")
    first = embedding.VectorStore("pytest")
    first.add_documents(["original"])
    first.save_vector_store(tmp_path)

    second = embedding.VectorStore("pytest")
    second.add_documents(["replacement"])
    mocker.patch.object(
        second, "_serialize_document", side_effect=OSError("disk")
    )
    with pytest.raises(OSError, match="disk"):
        second.save_vector_store(tmp_path)

    reopened = embedding.VectorStore("pytest")
    reopened.load_vector_store(tmp_path)
    assert reopened.search("query", k=1)[0].page_content == "original"


def test_invalid_corpus_components_are_rejected(tmp_path, mocker):
    """Reject a changed text file even if the document count matches.

    Args:
        tmp_path: Isolated processed corpus directory.
        mocker: Model patch for deterministic vectors.
    """
    model = mocker.patch.object(embedding, "st").return_value
    model.encode.return_value = np.asarray([[0.3, 0.9]], dtype="float32")
    store = embedding.VectorStore("pytest")
    store.add_documents(["original"])
    store.save_vector_store(tmp_path)
    document_file = next(Path(tmp_path).rglob("documents.jsonl"))
    content = document_file.read_text(encoding="utf-8")
    document_file.write_text(
        content.replace("original", "alterado"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="integridade"):
        embedding.VectorStore("pytest").load_vector_store(tmp_path)


def test_reingestion_replaces_only_the_selected_edition(tmp_path, mocker):
    """Replace an edition's contents and retain other indexed editions.

    Args:
        tmp_path: Isolated processed corpus directory.
        mocker: Controlled model and tokenizer for the small test index.
    """
    model = mocker.patch.object(embedding, "st").return_value
    model.max_seq_length = 128
    model.tokenizer.encode.side_effect = lambda text, **kw: text.split()
    model.encode.side_effect = lambda texts, **kw: np.ones(
        (len(texts), 2), dtype="float32"
    )
    corpus = embedding.Corpus(tmp_path, "pytest")
    existing = Document(
        page_content="Primeira edição",
        metadata={"document_id": "rpm-2025-03", "page": 3},
    )
    other = Document(
        page_content="Segunda edição",
        metadata={"document_id": "rpm-2025-06", "page": 2},
    )
    corpus.publish([existing, other], False, 128)
    pinned = embedding.generation_path(tmp_path)
    assert pinned is not None
    replacement = Document(
        page_content="Primeira edição corrigida",
        metadata={"document_id": "rpm-2025-03", "page": 3},
    )
    corpus.publish([replacement], False, 128)
    contents = [doc.page_content for doc in corpus.snapshot().documents]
    assert sorted(contents) == sorted(
        [
            replacement.page_content,
            other.page_content,
        ]
    )
    assert model.encode.call_args.args[0] == [replacement.page_content]
    assert sorted(
        doc.page_content for doc in corpus.snapshot(pinned).documents
    ) == sorted([existing.page_content, other.page_content])
    assert sorted(doc.page_content for doc in corpus.snapshot().documents) == (
        sorted([replacement.page_content, other.page_content])
    )


def test_catalog_accepts_links_from_chat_citations():
    """Resolve the same catalog edition when following a cited page."""
    linked = (
        "https://bcb.gov.br/content/copom/atascopom/"
        "Copom269-not20250319269.pdf#page=6"
    )
    source = ingestion.source_for_url(linked)
    assert source.document_id == "copom-269"
    assert source.url == linked.replace("bcb.gov.br", "www.bcb.gov.br")[:-7]
