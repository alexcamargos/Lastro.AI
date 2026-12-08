"""Compose application services with the concrete local adapters."""

from functools import lru_cache, partial
from pathlib import Path

from sentence_transformers import CrossEncoder

from lastro_ai import config as Cfg
from lastro_ai.agent.core import LastroAgent
from lastro_ai.agent.services.groq import create_groq_model
from lastro_ai.agent.services.ollama import create_ollama_model
from lastro_ai.agent.tools.retrieval import Retriever
from lastro_ai.api.qa import Scope
from lastro_ai.core.copom_analytics import (
    audit_rows,
    build_copom_analyses,
    vocabulary_summary,
)
from lastro_ai.core.embedding import Corpus, generation_path, read_pages
from lastro_ai.core.extracting import normalize_document
from lastro_ai.core.ingestion import archive_document
from lastro_ai.core.pipeline import IngestionPipeline
from lastro_ai.core.prompts import load_system_prompt
from lastro_ai.core.rates import history_path, read_history, refresh_history


@lru_cache(maxsize=1)
def corpus() -> Corpus:
    """Share the processed corpus reader inside this process.

    Returns:
        Generation-aware FAISS corpus.
    """
    return Corpus(Cfg.VECTOR_STORE_DIR, Cfg.EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def _reranker() -> CrossEncoder:
    """Load the reranker on first use.

    Returns:
        Shared pairwise multilingual reranker model.
    """
    return CrossEncoder(Cfg.RERANKER_MODEL_NAME)


def _rank(pairs: list[list[str]]) -> list[float]:
    """Score pairs using the configured reranker.

    Args:
        pairs: Query and evidence text pairs.

    Returns:
        Relevance scores in input order.
    """
    return [float(score) for score in _reranker().predict(pairs)]


def retriever() -> Retriever:
    """Connect retrieval with the current corpus.

    Returns:
        Scoped retriever backed by an immutable snapshot.
    """
    return Retriever(corpus().snapshot, _rank)


def ingestion_pipeline(*, reuse_archived: bool = False) -> IngestionPipeline:
    """Connect official ingestion to normalized and processed storage.

    Args:
        reuse_archived: Read known raw editions from their archived bytes.

    Returns:
        Pipeline configured to publish generations to the local corpus.
    """
    return IngestionPipeline(
        partial(
            archive_document,
            root=Cfg.RAW_DATA_DIR,
            reuse_archived=reuse_archived,
        ),
        partial(normalize_document, root=Cfg.INTERIM_DIR),
        corpus().publish,
    )


def validate_prompt() -> str:
    """Validate the selected prompt before running an agent or server.

    Returns:
        Packaged instructions for the configured profile.
    """
    return load_system_prompt(Cfg.PROMPT_PROFILE)


def create_agent(
    provider: str | None = None,
    scope: Scope = Scope(),
) -> LastroAgent:
    """Connect a supported provider and the shared corpus to one session.

    Args:
        provider: Provider override.
        scope: Optional session scope to retain.

    Returns:
        Conversational agent bound to the selected model.

    Raises:
        ValueError: The provider or configuration is invalid.
    """
    prompt = validate_prompt()
    selected = (provider or Cfg.LLM_PROVIDER).lower()
    factories = {"groq": create_groq_model, "ollama": create_ollama_model}
    if selected not in factories:
        raise ValueError(f"Provedor não suportado: {selected}")
    if selected == "groq" and not Cfg.GROQ_API_KEY:
        raise ValueError("Configure GROQ_API_KEY ou selecione Ollama.")
    model = factories[selected](None)

    def generate(messages: list[tuple[str, str]]) -> str:
        """Return provider text while omitting reasoning metadata.

        Args:
            messages: System and user messages.

        Returns:
            Structured response text emitted by the model.
        """
        return model.invoke(messages).text

    return LastroAgent(retriever().retrieve, generate, prompt, scope)


def update_selic() -> int:
    """Fetch and publish the official Selic history.

    Returns:
        Number of meetings included in the processed history.
    """
    return refresh_history(
        Cfg.RAW_DATA_DIR,
        Cfg.INTERIM_DIR,
        Cfg.SELIC_HISTORY_DIR,
    )


def dashboard_versions() -> tuple[str, str]:
    """Resolve immutable versions for one dashboard rerun.

    Returns:
        Corpus and official history version paths as cache keys.
    """
    corpus_path = generation_path(Cfg.VECTOR_STORE_DIR)
    selic_path = history_path(Cfg.SELIC_HISTORY_DIR)
    return str(corpus_path or ""), str(selic_path or "")


def dashboard_data(versions: tuple[str, str]) -> tuple[list, list, list]:
    """Build dashboard metrics for the specified immutable versions.

    Args:
        versions: Published corpus and official history paths.

    Returns:
        Meeting analysis, vocabulary and official-rate comparisons.
    """
    corpus_path, selic_path = versions
    pages = read_pages(Path(corpus_path)) if corpus_path else []
    rates = read_history(Path(selic_path)) if selic_path else []
    analyses = build_copom_analyses(pages, rates)
    return analyses, vocabulary_summary(analyses), audit_rows(analyses)
