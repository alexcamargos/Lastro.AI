"""Compose application services with the concrete local adapters."""

from collections.abc import Callable
from datetime import date
from functools import lru_cache, partial
from pathlib import Path
from typing import cast

import pandas as pd
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from lastro_ai import config as Cfg
from lastro_ai.agent.core import LastroAgent
from lastro_ai.agent.services.groq import create_groq_model
from lastro_ai.agent.services.ollama import create_ollama_model
from lastro_ai.agent.tools.retrieval import Retriever
from lastro_ai.api.qa import Evidence, Retrieval, Scope
from lastro_ai.core.copom_analytics import (
    audit_rows,
    build_copom_analyses,
    copom_lexicon_source,
    copom_page_has_reading_order,
    load_copom_lexicon,
    macro_context,
    reading_guide,
    vocabulary_summary,
)
from lastro_ai.core.embedding import Corpus, generation_path, read_pages
from lastro_ai.core.extracting import normalize_document
from lastro_ai.core.focus import (
    compare_focus,
    focus_path,
    read_focus,
    refresh_focus,
)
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


def _create_generator(
    provider: str | None = None,
    *,
    reasoning: bool | None = None,
) -> Callable[[list[tuple[str, str]]], str]:
    """Bind text generation to a supported provider.

    Args:
        provider: Provider override.
        reasoning: Optional Ollama thinking-mode override.

    Returns:
        Function returning the selected model's response text.

    Raises:
        ValueError: The provider or configuration is invalid.
    """
    selected = (provider or Cfg.LLM_PROVIDER).lower()
    factories = {"groq": create_groq_model, "ollama": create_ollama_model}
    if selected not in factories:
        raise ValueError(f"Provedor não suportado: {selected}")
    if selected == "groq" and not Cfg.GROQ_API_KEY:
        raise ValueError("Configure GROQ_API_KEY ou selecione Ollama.")
    model = factories[selected](None)
    generator = (
        model.bind(reasoning=reasoning)
        if selected == "ollama" and reasoning is not None
        else model
    )

    def generate(messages: list[tuple[str, str]]) -> str:
        """Return provider text while omitting reasoning metadata.

        Args:
            messages: System and user messages.

        Returns:
            Structured response text emitted by the model.
        """
        return generator.invoke(messages).text

    return generate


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
    """
    prompt = validate_prompt()
    generate = _create_generator(provider)
    return LastroAgent(retriever().retrieve, generate, prompt, scope)


def _minutes_evidence(
    corpus_path: str, meeting: int, *, integrated: bool = False
) -> tuple[Evidence, ...] | str:
    """Bind the selected thematic excerpts to their official PDF pages.

    Args:
        corpus_path: The same immutable generation shown by the dashboard.
        meeting: Selected Copom meeting number.
        integrated: Include further context on fiscal conditions and risks.

    Returns:
        Evidence or a message explaining the documentary coverage gap.
    """
    pages: list[Document] = sorted(
        (
            page
            for page in read_pages(Path(corpus_path))
            if page.metadata.get("document_type") == "ata_copom"
            and page.metadata.get("meeting_number") == meeting
            and page.page_content.strip()
        ),
        key=lambda page: page.metadata["page"],
    )
    if not pages:
        return "A ata selecionada está sem texto na geração publicada."
    if not all(copom_page_has_reading_order(page) for page in pages):
        return "Republique a ata para corrigir a leitura das colunas do PDF."
    briefs, _ = reading_guide(meeting, pages)
    selections = [entry for brief in briefs for entry in brief["excerpts"]]
    if integrated:
        selections.extend(macro_context(pages))
    excerpts: dict[int, list[str]] = {}
    for text, page_number in selections:
        page_excerpts = excerpts.setdefault(page_number, [])
        if text not in page_excerpts:
            page_excerpts.append(text)
    if not excerpts:
        return "Não encontrei trechos suficientes para resumir a ata."

    return tuple(
        Evidence(
            identifier=f"E{index}",
            document_id=page.metadata.get("document_id", f"copom-{meeting}"),
            reference_date=page.metadata["reference_date"],
            url=page.metadata["source"],
            page=page.metadata["page"],
            text="\n\n".join(excerpts[page.metadata["page"]]),
        )
        for index, page in enumerate(
            (page for page in pages if page.metadata["page"] in excerpts),
            start=1,
        )
    )


def dashboard_summary(corpus_path: str, meeting: int) -> str:
    """Summarize the selected published minutes with validated citations.

    Args:
        corpus_path: The same immutable generation shown by the dashboard.
        meeting: Selected Copom meeting number.

    Returns:
        Summary Markdown and links to the cited PDF pages.
    """
    evidence = _minutes_evidence(corpus_path, meeting)
    if isinstance(evidence, str):
        return evidence
    agent = LastroAgent(
        lambda _question, resolved: Retrieval(resolved, evidence),
        _create_generator(reasoning=False),
        validate_prompt(),
        Scope(kinds=("ata_copom",), meetings=(meeting,)),
    )
    return agent.answer(
        f"Resuma a ata da {meeting}ª reunião do Copom em até cinco pontos "
        "curtos. Cubra a decisão e sua justificativa, inflação e "
        "expectativas, atividade econômica, balanço de riscos e orientação "
        "para os próximos passos, quando constarem dos trechos. Distinga "
        "indicadores já observados, projeções do Copom e expectativas do "
        "Focus. Preserve a relação temporal descrita em cada trecho."
    ).markdown()


def _focus_evidence(
    focus: pd.DataFrame, reference_date: str, first_id: int
) -> tuple[Evidence, ...]:
    """Format comparable pre-decision Focus data for the language model.

    Args:
        focus: Published medians with typed collection dates.
        reference_date: ISO date of the selected Copom decision.
        first_id: First available sequential evidence number.

    Returns:
        One citation per available annual horizon, up to four horizons.
    """
    cutoff = pd.Timestamp(reference_date)
    comparison = compare_focus(focus, cutoff)
    if comparison.empty:
        return ()
    horizons = comparison.loc[
        comparison["target_year"].between(cutoff.year, cutoff.year + 3)
    ].sort_values(["target_year", "indicator"])

    evidence = []
    for index, (year, rows) in enumerate(
        horizons.groupby("target_year"), start=first_id
    ):
        lines = [f"Medianas da Pesquisa Focus (BCB) para {year}."]
        for row in rows.itertuples(index=False):
            exchange = row.indicator == "Câmbio"
            level_unit = "R$/US$" if exchange else "%"
            revision_unit = "R$/US$" if exchange else "p.p."
            collected_on = cast(pd.Timestamp, row.observation)
            collection = collected_on.strftime("%d/%m/%Y")
            level = f"{row.median:.2f}".replace(".", ",")
            line = (
                f"{row.indicator}: {level} {level_unit}. Coleta {collection}."
            )
            if pd.notna(row.revision):
                revision = f"{row.revision:+.2f}".replace(".", ",")
                previous_on = cast(pd.Timestamp, row.observation_previous)
                prior = previous_on.strftime("%d/%m/%Y")
                line += f" Revisão em 4 semanas: {revision} {revision_unit}"
                line += f" frente à coleta de {prior}."
            lines.append(line)
        evidence.append(
            Evidence(
                identifier=f"E{index}",
                document_id=f"Pesquisa Focus – projeções para {year}",
                reference_date=rows["observation"].max().date().isoformat(),
                url=Cfg.FOCUS_CATALOG_URL,
                page=None,
                text="\n".join(lines),
            )
        )
    return tuple(evidence)


def dashboard_macro_analysis(
    corpus_path: str, meeting: int, focus: pd.DataFrame
) -> str:
    """Relate the economic assessment in the minutes to prior expectations.

    Args:
        corpus_path: Published generation selected in the panel.
        meeting: Selected Copom meeting number.
        focus: Published Focus collection used by the panel.

    Returns:
        Macro analysis with official citations and any coverage gap.
    """
    minutes = _minutes_evidence(corpus_path, meeting, integrated=True)
    if isinstance(minutes, str):
        return minutes

    expectations = _focus_evidence(
        focus, minutes[0].reference_date, first_id=len(minutes) + 1
    )
    evidence = minutes + expectations
    coverage = (
        "Dedique um parágrafo a relacionar o cenário da ata com uma mediana "
        "ou revisão relevante da coleta do Focus anterior à decisão. Nomeie "
        "o indicador e o ano projetado. Cite a página da ata e a evidência "
        "da pesquisa para cada ano mencionado nesse parágrafo."
        if expectations
        else "As evidências cobrem a ata. Use as expectativas mencionadas "
        "pelo Copom apenas quando o texto as registrar."
    )
    agent = LastroAgent(
        lambda _question, resolved: Retrieval(resolved, evidence),
        _create_generator(reasoning=False),
        validate_prompt(),
        Scope(kinds=("ata_copom",), meetings=(meeting,)),
    )
    answer = agent.answer(
        f"Faça uma análise macroeconômica integrada da {meeting}ª reunião do "
        "Copom. Escreva até cinco parágrafos curtos. Abra com a decisão e a "
        "leitura central do cenário. Relacione inflação e expectativas com "
        "atividade e emprego. Explique os riscos, a sinalização de juros e o "
        "papel do fiscal, do câmbio e do exterior quando houver evidência. "
        "Identifique o que o Comitê observou ou projetou e o que o mercado "
        "esperava. Use as revisões do Focus quando ajudarem a explicar a "
        "direção das expectativas. Compare o mesmo indicador, unidade e ano. "
        "Use revisão para mudanças da mesma série entre coletas. Descreva "
        "divergências entre projeções do Copom e do mercado como diferenças "
        "entre fontes. Preserve o período e a direção de cada observação. "
        "Trate relações inferidas como interpretações e preserve a "
        "atribuição de mecanismos ao Copom. Cite a evidência específica "
        "de cada afirmação do parágrafo. Limite-se às evidências e evite "
        "previsões próprias de juros ou câmbio e recomendações de alocação. "
        + coverage
    )
    if (
        answer.status == "ok"
        and expectations
        and not any(
            any(source.page is not None for source in group)
            and any(source.page is None for source in group)
            for group in answer.citation_groups
        )
    ):
        return (
            "A análise não conseguiu relacionar a ata e o Focus. "
            "Tente novamente."
        )
    if not expectations:
        return (
            "O acervo do Focus está sem dados para este recorte. "
            "A análise usa as evidências da ata.\n\n" + answer.markdown()
        )
    return answer.markdown()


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


def update_focus(start_year: int, end_year: int | None = None) -> int:
    """Publish the market expectations covering the requested years.

    Args:
        start_year: First observation year.
        end_year: Last observation year, defaulting to the current year.

    Returns:
        Number of Focus observations published.
    """
    return refresh_focus(
        Cfg.RAW_DATA_DIR,
        Cfg.INTERIM_DIR,
        Cfg.FOCUS_HISTORY_DIR,
        start_year,
        end_year if end_year is not None else date.today().year,
    )


def dashboard_focus_version() -> str:
    """Resolve the published Focus version for the dashboard cache.

    Returns:
        Immutable Parquet path or an empty string before publication.
    """
    return str(focus_path(Cfg.FOCUS_HISTORY_DIR) or "")


def dashboard_focus(version: str) -> pd.DataFrame:
    """Read the Focus version selected for the dashboard rerun.

    Args:
        version: Immutable processed snapshot path.

    Returns:
        Published daily expectations or an empty frame before ingestion.
    """
    return read_focus(Path(version)) if version else pd.DataFrame()


def dashboard_versions() -> tuple[str, str, bytes]:
    """Resolve immutable versions for one dashboard rerun.

    Returns:
        Corpus and official history paths and the exact lexicon bytes.
    """
    corpus_path = generation_path(Cfg.VECTOR_STORE_DIR)
    selic_path = history_path(Cfg.SELIC_HISTORY_DIR)
    return (
        str(corpus_path or ""),
        str(selic_path or ""),
        copom_lexicon_source(),
    )


def dashboard_data(
    versions: tuple[str, str, bytes],
) -> tuple[list, list, list]:
    """Build dashboard metrics for the specified immutable versions.

    Args:
        versions: Published corpus and Selic paths and lexicon bytes.

    Returns:
        Meeting analysis, vocabulary and official-rate comparisons.
    """
    corpus_path, selic_path, lexicon_source = versions
    lexicon = load_copom_lexicon(lexicon_source)
    pages = read_pages(Path(corpus_path)) if corpus_path else []
    rates = read_history(Path(selic_path)) if selic_path else []
    analyses = build_copom_analyses(pages, rates, lexicon)
    return (
        analyses,
        vocabulary_summary(analyses, lexicon),
        audit_rows(analyses),
    )
