"""Persistent FAISS generations and semantic search."""

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Any
from uuid import uuid4

import faiss
import numpy as np
from filelock import FileLock
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer as st

from lastro_ai import config as Cfg

INDEX = "index.faiss"
DOCUMENTS = "documents.jsonl"
PAGES = "pages.jsonl"
CURRENT = "CURRENT"
MANIFEST = "manifest.json"
SCHEMA_VERSION = 2


def generation_path(directory: Path) -> Path | None:
    """Resolve one published generation.

    Args:
        directory: Root of the processed corpus.

    Returns:
        Immutable directory selected by CURRENT, if any.

    Raises:
        ValueError: The pointer is malformed.
    """
    try:
        generation = (directory / CURRENT).read_text("ascii").strip()
    except FileNotFoundError:
        return None
    if not re.fullmatch(r"[0-9a-f]{32}", generation):
        raise ValueError("Identificador de geração inválido.")
    return directory / "generations" / generation


def _digest(path: Path) -> str:
    """Compute the file SHA-256 in bounded memory.

    Args:
        path: File to hash.

    Returns:
        Hexadecimal SHA-256.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def validated_generation(path: Path) -> dict:
    """Check the immutable components before opening the index.

    Args:
        path: Generation directory.

    Returns:
        Validated manifest.

    Raises:
        ValueError: Component integrity or schema validation failed.
    """
    manifest = json.loads((path / MANIFEST).read_text("utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Versão incompatível do índice. Reconstrua o acervo.")
    if any(
        _digest(path / name) != manifest["sha256"].get(name)
        for name in (INDEX, DOCUMENTS, PAGES)
    ):
        raise ValueError("Falha de integridade na geração do índice vetorial.")
    return manifest


def read_pages(path: Path) -> list[Document]:
    """Read normalized pages from a fully validated generation.

    Args:
        path: Immutable generation directory.

    Returns:
        Normalized pages with their official provenance.
    """
    validated_generation(path)
    return _read_documents(path / PAGES)


def _read_documents(path: Path) -> list[Document]:
    """Decode a JSONL document component.

    Args:
        path: Component to read.

    Returns:
        Text documents in persisted order.
    """
    with path.open(encoding="utf-8") as stream:
        return [
            Document(**json.loads(line)) for line in stream if line.strip()
        ]


class VectorStore:
    """Own the index and the texts for one immutable generation."""

    def __init__(self, model_name: str, model: st | None = None) -> None:
        """Initialize an empty store without loading model weights.

        Args:
            model_name: Model name or local snapshot directory.
            model: Optional model shared across generations.
        """
        self.model_name = model_name
        self._model = model
        self.index: Any = None
        self.documents: list[Document] = []
        self.pages: list[Document] = []
        self.document_ids: set[str] = set()

    @property
    def model(self) -> st:
        """Return the embedding model, loading it on first use.

        Returns:
            Configured sentence transformer.
        """
        if self._model is None:
            self._model = st(self.model_name)
        return self._model

    @staticmethod
    def _serialize_document(document: Document) -> str:
        """Serialize one document with its provenance.

        Args:
            document: Chunk or normalized page.

        Returns:
            One JSON object for the JSONL component.
        """
        return json.dumps(
            {
                "page_content": document.page_content,
                "metadata": document.metadata,
            },
            ensure_ascii=False,
        )

    def _write_documents(self, path: Path, documents: list[Document]) -> None:
        """Write a complete text component to a pending generation.

        Args:
            path: Pending output path.
            documents: Pages or chunks to persist.
        """
        with path.open("w", encoding="utf-8") as stream:
            for document in documents:
                stream.write(self._serialize_document(document) + "\n")

    def save_vector_store(self, directory: Path) -> None:
        """Publish a complete generation via one atomic pointer swap.

        Args:
            directory: Root directory of the processed corpus.
        """
        if self.index is None or not self.documents:
            return

        generations = directory / "generations"
        generations.mkdir(parents=True, exist_ok=True)
        generation = uuid4().hex

        with TemporaryDirectory(dir=directory) as temporary:
            pending = Path(temporary) / generation
            pending.mkdir()
            faiss.write_index(self.index, str(pending / INDEX))
            self._write_documents(pending / DOCUMENTS, self.documents)
            self._write_documents(pending / PAGES, self.pages)
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "embedding_model_name": self.model_name,
                "embedding_dimension": self.index.d,
                "document_count": len(self.documents),
                "page_count": len(self.pages),
                "sha256": {
                    name: _digest(pending / name)
                    for name in (INDEX, DOCUMENTS, PAGES)
                },
            }
            (pending / MANIFEST).write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            os.replace(pending, generations / generation)
            pointer = Path(temporary) / CURRENT
            pointer.write_text(generation + "\n", encoding="ascii")
            os.replace(pointer, directory / CURRENT)

    def load_vector_store(
        self,
        directory: Path,
        *,
        generation: Path | None = None,
    ) -> None:
        """Validate files and replace in-memory state together.

        Args:
            directory: Root directory containing the CURRENT pointer.
            generation: Pinned generation, if already resolved by the caller.

        Raises:
            ValueError: The active generation has incompatible components.
        """
        path = generation or generation_path(directory)
        if path is None:
            self.index = None
            self.documents = []
            self.pages = []
            self.document_ids = set()
            return
        manifest = validated_generation(path)
        pages = _read_documents(path / PAGES)
        if len(pages) != manifest["page_count"]:
            raise ValueError("Contagem de páginas divergente no manifesto.")
        if manifest["embedding_model_name"] != self.model_name:
            raise ValueError(
                "Modelo de embedding alterado. Reconstrua o acervo."
            )
        index = faiss.read_index(str(path / INDEX))
        documents = _read_documents(path / DOCUMENTS)
        if (
            index.ntotal != len(documents)
            or len(documents) != manifest["document_count"]
            or index.d != manifest["embedding_dimension"]
        ):
            raise ValueError("Dimensão ou contagem divergente no índice.")
        self.index = index
        self.documents = documents
        self.pages = pages
        self.document_ids = {doc.metadata["chunk_id"] for doc in documents}

    def discard_editions(self, editions: set[str]) -> None:
        """Remove the chunks being replaced and retain unrelated vectors.

        Args:
            editions: Catalog identities selected for replacement.
        """
        if self.index is None:
            return
        positions = np.asarray(
            [
                position
                for position, doc in enumerate(self.documents)
                if doc.metadata.get("document_id") not in editions
            ],
            dtype="int64",
        )
        if len(positions) == len(self.documents):
            return
        index = faiss.IndexFlatL2(self.index.d)
        if positions.size:
            index.add(self.index.reconstruct_batch(positions))
        self.index = index
        self.documents = [self.documents[position] for position in positions]
        self.document_ids = {
            doc.metadata["chunk_id"] for doc in self.documents
        }

    def add_documents(self, documents: list[Document] | list[str]) -> None:
        """Embed distinct chunks in their insertion order.

        Args:
            documents: Chunk records or plain strings for local callers.

        Raises:
            ValueError: The model dimension differs from the open index.
        """
        seen = set(self.document_ids)
        new_documents = []
        for item in documents:
            doc = (
                item
                if isinstance(item, Document)
                else Document(page_content=str(item))
            )
            identity = "\n".join(
                str(doc.metadata.get(key, ""))
                for key in ("document_id", "source", "page", "sha256")
            )
            key = hashlib.sha256(
                f"{identity}\n{doc.page_content}".encode()
            ).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            new_documents.append(
                Document(
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "chunk_id": key},
                )
            )
        if not new_documents:
            return
        vectors = self.model.encode(
            [doc.page_content for doc in new_documents],
            normalize_embeddings=True,
        )
        vectors = np.asarray(vectors, dtype="float32")
        if self.index is None:
            self.index = faiss.IndexFlatL2(vectors.shape[1])
        elif self.index.d != vectors.shape[1]:
            raise ValueError("Dimensão dos embeddings diverge do índice.")
        self.index.add(vectors)
        self.documents.extend(new_documents)
        self.document_ids = seen

    def index_pages(self, pages: list[Document], size: int) -> None:
        """Index normalized pages using the embedding token budget.

        Args:
            pages: Normalized pages, each with separate Markdown tables.
            size: Maximum token budget for each indexed chunk.

        Raises:
            ValueError: The requested token budget is too small.
        """
        limit = min(size, self.model.max_seq_length)
        if limit < 8:
            raise ValueError("O limite deve ser de pelo menos 8 tokens.")

        @lru_cache(maxsize=8192)
        def token_count(text: str) -> int:
            """Count tokens including the model's special tokens.

            Args:
                text: Candidate chunk.

            Returns:
                Number of input tokens.
            """
            return len(
                self.model.tokenizer.encode(
                    text,
                    truncation=False,
                    verbose=False,
                )
            )

        def split(text: str, budget: int) -> list[str]:
            """Split text and enforce the final encoded length.

            Args:
                text: Input block.
                budget: Token budget including special tokens.

            Returns:
                Token-bounded text chunks.
            """
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=budget,
                chunk_overlap=min(Cfg.CHUNK_OVERLAP, budget // 4),
                length_function=token_count,
            )
            chunks = []
            for chunk in splitter.split_text(text):
                if token_count(chunk) <= budget:
                    chunks.append(chunk)
                else:
                    middle = len(chunk) // 2
                    chunks.extend(split(chunk[:middle], budget))
                    chunks.extend(split(chunk[middle:], budget))
            return chunks

        documents: list[Document] = []
        for page in pages:
            metadata = {
                key: val
                for key, val in page.metadata.items()
                if key != "tables"
            }
            texts = split(page.page_content, limit)
            for table in page.metadata.get("tables", []):
                header, *rows = table.splitlines()
                if not rows:
                    texts.extend(split(header, limit))
                for row in rows:
                    combined = f"{header}\n{row}"
                    if token_count(combined) <= limit:
                        texts.append(combined)
                    else:
                        columns = header.strip("|").split("|")
                        cells = row.strip("|").split("|")
                        for label, cell in zip(columns, cells, strict=False):
                            texts.extend(
                                split(f"{label.strip()} {cell}", limit)
                            )
            documents.extend(
                Document(page_content=text, metadata=metadata)
                for text in texts
            )
        self.add_documents(documents)

    def search(
        self,
        query: str,
        k: int = 3,
        document_ids: set[str] | None = None,
    ) -> list[Document]:
        """Find candidates inside the selected editions.

        Args:
            query: Natural-language query.
            k: Maximum number of candidates.
            document_ids: Allowed catalog identities, if scoped.

        Returns:
            Nearest chunks, ordered by ascending L2 distance.
        """
        if self.index is None or not self.documents or k <= 0:
            return []
        positions = None
        if document_ids is not None:
            positions = np.asarray(
                [
                    i
                    for i, doc in enumerate(self.documents)
                    if doc.metadata.get("document_id") in document_ids
                ],
                dtype="int64",
            )
            if not positions.size:
                return []
        query_vector = np.asarray(
            self.model.encode([query], normalize_embeddings=True),
            dtype="float32",
        )
        if positions is None:
            _, indices = self.index.search(
                query_vector, min(k, len(self.documents))
            )
            selected = indices[0]
        else:
            candidates = self.index.reconstruct_batch(positions)
            distances = ((candidates - query_vector) ** 2).sum(axis=1)
            selected = positions[np.argsort(distances, kind="stable")[:k]]
        return [self.documents[i] for i in selected if i >= 0]


class Corpus:
    """Serialize writers and share immutable reader snapshots."""

    def __init__(self, root: Path, model_name: str) -> None:
        """Connect a processed corpus and its embedding configuration.

        Args:
            root: Processed directory.
            model_name: Configured embedding model.
        """
        self.root = root
        self.model_name = model_name
        self._generation: Path | None = None
        self._store: VectorStore | None = None
        self._lock = RLock()

    def snapshot(self, generation: Path | None = None) -> VectorStore:
        """Return a validated snapshot for one request.

        Args:
            generation: Dashboard generation, if already selected.

        Returns:
            Immutable reader view of the selected generation.
        """
        with self._lock:
            generation = generation or generation_path(self.root)
            if self._store is None or generation != self._generation:
                model = self._store._model if self._store is not None else None
                store = VectorStore(self.model_name, model)
                if generation is not None:
                    store.load_vector_store(self.root, generation=generation)
                self._store = store
                self._generation = generation
            return self._store

    def publish(
        self,
        pages: list[Document],
        replace_all: bool,
        size: int,
    ) -> None:
        """Publish an update while retaining unrelated editions.

        Args:
            pages: Normalized pages of complete editions.
            replace_all: Build a fresh corpus from these editions.
            size: Maximum embedding input tokens.
        """
        if not pages:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with FileLock(self.root / ".publish.lock"):
            store = VectorStore(self.model_name)
            if not replace_all:
                store.load_vector_store(self.root)
            updated = {page.metadata["document_id"] for page in pages}
            store.discard_editions(updated)
            kept = [
                page
                for page in store.pages
                if page.metadata["document_id"] not in updated
            ]
            store.pages = sorted(
                kept + pages,
                key=lambda page: (
                    page.metadata["document_id"],
                    page.metadata["page"],
                ),
            )
            store.index_pages(pages, size)
            store.save_vector_store(self.root)
