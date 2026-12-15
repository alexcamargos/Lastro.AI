"""Compose application services with the concrete local adapters."""

from collections.abc import Callable
from datetime import date
from decimal import Decimal
from functools import lru_cache, partial
from pathlib import Path
from threading import Event
from typing import cast

import pandas as pd
from filelock import Timeout
from langchain_core.documents import Document
from loguru import logger
from sentence_transformers import CrossEncoder

from lastro_ai import config as Cfg
from lastro_ai.agent.core import LastroAgent
from lastro_ai.agent.services.groq import create_groq_model
from lastro_ai.agent.services.ollama import create_ollama_model
from lastro_ai.agent.tools.retrieval import Retriever
from lastro_ai.api.copom import (
    LexicalTone,
    Meeting,
    NoteSource,
    Projection,
    Release,
    ReleaseRef,
)
from lastro_ai.api.qa import Evidence, Retrieval, Scope
from lastro_ai.core.copom_analytics import (
    audit_rows,
    build_copom_analyses,
    copom_lexicon_source,
    copom_page_has_reading_order,
    load_copom_lexicon,
    macro_context,
    reading_guide,
    score_statement,
    vocabulary_summary,
)
from lastro_ai.core.copom_comparison import (
    compare_projections,
    extract_release,
)
from lastro_ai.core.copom_feed import CopomFeed, release_url
from lastro_ai.core.embedding import Corpus, generation_path, read_pages
from lastro_ai.core.extracting import normalize_document
from lastro_ai.core.focus import (
    compare_focus,
    focus_path,
    read_focus,
    refresh_focus,
)
from lastro_ai.core.ingestion import archive_document
from lastro_ai.core.meeting_note import build_note, note_csv
from lastro_ai.core.note_pdf import note_pdf
from lastro_ai.core.pipeline import IngestionPipeline
from lastro_ai.core.prompts import load_system_prompt, load_task_prompt
from lastro_ai.core.rates import history_path, read_history, refresh_history


def _copom_feed() -> CopomFeed:
    """Connect official data collection, storage and document extraction.

    Returns:
        Copom feed shared through the configured data directory.
    """
    return CopomFeed(
        Cfg.RAW_DATA_DIR, Cfg.INTERIM_DIR, Cfg.COPOM_FEED_DIR, extract_release
    )


def update_copom() -> bool:
    """Update the official agenda and publications immediately.

    Returns:
        Whether the three official feeds refreshed successfully.
    """
    return _copom_feed().refresh()


def poll_copom(stop: Event) -> None:
    """Update official Copom data at startup and while the web server runs.

    Args:
        stop: Signal that the server is shutting down.
    """
    while not stop.is_set():
        try:
            update_copom()
        except Timeout:
            logger.info("Já há uma atualização do Copom em andamento.")
        except OSError as error:
            logger.warning("Falha ao iniciar atualização do Copom: {}", error)
        stop.wait(Cfg.COPOM_REFRESH_SECONDS)


def dashboard_meetings() -> tuple[Meeting, ...]:
    """Read the published Copom agenda and document catalog.

    Returns:
        Scheduled and published meetings without accessing the network.
    """
    return _copom_feed().meetings()


def dashboard_release(ref: ReleaseRef) -> Release | None:
    """Read the official comparison evidence for one publication.

    Args:
        ref: Identity of a published communiqué or minutes.

    Returns:
        Available documentary evidence for the selected edition.
    """
    return _copom_feed().document(ref)


def preceding_meeting(
    meeting: Meeting, catalog: tuple[Meeting, ...]
) -> Meeting | None:
    """Find the official meeting immediately before the selected one.

    Args:
        meeting: Selected meeting with its official number, if assigned.
        catalog: Published official agenda and release catalog.

    Returns:
        Entry corresponding to the preceding meeting, if covered.
    """
    if meeting.number is None:
        return None
    return next(
        (item for item in catalog if item.number == meeting.number - 1), None
    )


def dashboard_statement_tones(
    current: ReleaseRef,
    previous: ReleaseRef | None,
    lexicon_source: bytes | None = None,
) -> tuple[LexicalTone | None, LexicalTone | None]:
    """Score two published statements with the same version of the lexicon.

    Args:
        current: Statement of the selected meeting.
        previous: Statement of the immediately preceding meeting, if known.
        lexicon_source: Pinned lexicon bytes, or the packaged default.

    Returns:
        Current and previous scores, absent when the official prose is missing.
    """
    lexicon = load_copom_lexicon(lexicon_source)
    scores = []
    for ref in (current, previous):
        release = (
            dashboard_release(ref)
            if ref and ref.kind == "comunicado"
            else None
        )
        text = release.statement_text if release else None
        scores.append(score_statement(text, lexicon) if text else None)
    return scores[0], scores[1]


def dashboard_note(
    meeting: Meeting,
    prior: Meeting | None,
    rates: tuple[float | None, float | None],
    indexed_source: str | None,
    focus_cutoff: date | None,
    focus_frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> tuple[bytes, bytes]:
    """Produce both downloads from the same selection of official sources.

    Args:
        meeting: Selected meeting.
        prior: Immediately preceding official meeting, if published.
        rates: Official rate and difference against the previous target.
        indexed_source: Source of the indexed minutes, if available.
        focus_cutoff: Last day included by the Focus widget.
        focus_frames: Meeting, annual and window estimates visible at the cut.

    Returns:
        One-page PDF and CSV bytes for the selected meeting.
    """
    pairs = (
        (prior.minutes if prior else None, meeting.minutes),
        (prior.statement if prior else None, meeting.statement),
    )
    older_ref, current_ref = next(
        (pair for pair in pairs if pair[0] and pair[1]),
        (None, meeting.minutes or meeting.statement),
    )
    before = dashboard_release(older_ref) if older_ref else None
    after = dashboard_release(current_ref) if current_ref else None
    comparable = all(
        release
        and (
            release.projections
            or release.projection_notes
            or release.risks
            or release.guidance
        )
        for release in (before, after)
    )
    if current_ref and current_ref.kind == "ata" and not comparable:
        fallback_older, fallback_current = pairs[1]
        if fallback_older and fallback_current:
            fallback_before = dashboard_release(fallback_older)
            fallback_after = dashboard_release(fallback_current)
            if fallback_before and fallback_after:
                older_ref, current_ref = fallback_older, fallback_current
                before, after = fallback_before, fallback_after
    sources = []
    if meeting.statement:
        sources.append(
            NoteSource(
                "decisao",
                "Comunicado da decisão",
                release_url(meeting.statement),
            )
        )
    elif meeting.minutes:
        sources.append(
            NoteSource(
                "decisao",
                "Ata oficial da reunião",
                release_url(meeting.minutes),
            )
        )
    elif indexed_source:
        sources.append(
            NoteSource("decisao", "Ata oficial da reunião", indexed_source)
        )
    if rates[1] is None and prior and prior.statement:
        sources.append(
            NoteSource(
                "decisao_anterior",
                "Comunicado da decisão anterior",
                release_url(prior.statement),
            )
        )
    for role, ref, release in (
        ("comparacao_anterior", older_ref, before),
        ("comparacao_atual", current_ref, after),
    ):
        if ref:
            label = "Ata" if ref.kind == "ata" else "Comunicado"
            sources.append(
                NoteSource(
                    role,
                    f"{label} da {ref.number}ª reunião",
                    release.url if release else release_url(ref),
                )
            )
    sources.extend(
        (
            NoteSource(
                "selic",
                "Histórico oficial da Selic",
                f"{Cfg.BCB_BASE_URL}/controleinflacao/historicotaxasjuros",
            ),
            NoteSource(
                "focus", "Séries da pesquisa Focus", Cfg.FOCUS_CATALOG_URL
            ),
            NoteSource(
                "boletins",
                "Arquivo dos boletins Focus",
                f"{Cfg.BCB_BASE_URL}/publicacoes/focus/cronologicos",
            ),
        )
    )
    if not (meeting.statement or meeting.minutes or indexed_source):
        sources.append(
            NoteSource(
                "calendario",
                "Calendário oficial do Copom",
                f"{Cfg.BCB_BASE_URL}/controleinflacao/copom",
            )
        )
    note = build_note(
        meeting,
        prior,
        rates,
        current_ref.kind if current_ref and older_ref else None,
        (before, after),
        compare_projections(before, after),
        focus_cutoff,
        focus_frames,
        tuple(sources),
    )
    return note_pdf(note), note_csv(note)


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


def retriever(corpus_version: str | None = None) -> Retriever:
    """Connect retrieval with the published corpus.

    Args:
        corpus_version: Pinned dashboard generation, when applicable.

    Returns:
        Scoped retriever backed by an immutable snapshot.
    """
    generation = Path(corpus_version) if corpus_version else None
    return Retriever(partial(corpus().snapshot, generation), _rank)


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
    *,
    default_scope: Scope = Scope(),
    corpus_version: str | None = None,
) -> LastroAgent:
    """Connect a supported provider and the shared corpus to one session.

    Args:
        provider: Provider override.
        scope: Optional session scope to retain.
        default_scope: Dashboard recorte for unqualified questions.
        corpus_version: Pinned dashboard generation, when applicable.

    Returns:
        Conversational agent bound to the selected model.
    """
    prompt = validate_prompt()
    generate = _create_generator(provider)
    retrieve = partial(
        retriever(corpus_version).retrieve, default=default_scope
    )
    return LastroAgent(retrieve, generate, prompt, scope)


def dashboard_question(
    question: str,
    provider: str,
    previous: Scope,
    meeting: int | None,
    corpus_version: str | None,
) -> tuple[str, Scope]:
    """Answer from the corpus and return the scope for the next turn.

    Args:
        question: User question from the dashboard.
        provider: Selected language model provider.
        previous: Last successfully resolved scope in this conversation.
        meeting: Dashboard meeting used as the initial reference, if any.
        corpus_version: Published generation shown when opening the minutes.

    Returns:
        Markdown with validated citations and the resolved scope.
    """
    default = (
        Scope(kinds=("ata_copom",), meetings=(meeting,))
        if meeting is not None
        else Scope()
    )
    agent = create_agent(
        provider,
        previous,
        default_scope=default,
        corpus_version=corpus_version,
    )
    return agent.run(question), agent.scope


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
        load_system_prompt("std"),
        Scope(kinds=("ata_copom",), meetings=(meeting,)),
    )
    return agent.answer(
        load_task_prompt("copom_summary", meeting=meeting)
    ).markdown()


def _focus_evidence(
    horizons: pd.DataFrame, first_id: int
) -> tuple[Evidence, ...]:
    """Format comparable pre-decision Focus data for the language model.

    Args:
        horizons: Pre-decision readings eligible for the narrative.
        first_id: First available sequential evidence number.

    Returns:
        One citation per available annual horizon, up to four horizons.
    """
    evidence = []
    for index, (year, rows) in enumerate(
        horizons.sort_values(["target_year", "indicator"]).groupby(
            "target_year"
        ),
        start=first_id,
    ):
        lines = [f"Medianas anuais da Pesquisa Focus (BCB) para {year}."]
        for row in rows.itertuples(index=False):
            exchange = row.indicator == "Câmbio"
            fiscal = str(row.indicator).startswith(("Resultado ", "Dívida "))
            level_unit = (
                "R$/US$" if exchange else "% do PIB" if fiscal else "%"
            )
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


def _ipca_comparison(
    annual: pd.DataFrame, official: Release, pdf_url: str
) -> str:
    """Present IPCA from both sources and subtract only matching horizons.

    Args:
        annual: Annual Focus readings available before the decision.
        official: Projections extracted from the official minutes table.
        pdf_url: Official minutes PDF used by the analysis.

    Returns:
        Markdown comparison with explicit calendar periods and sources.
    """
    copom = Release(
        official.url,
        tuple(p for p in official.projections if p.index == "IPCA"),
    )
    focus = Release(
        Cfg.FOCUS_CATALOG_URL,
        tuple(
            Projection(
                "IPCA",
                int(cast(float, row.target_year)),
                None,
                str(row.median),
            )
            for row in annual.loc[annual["indicator"].eq("IPCA")].itertuples()
        ),
    )
    if not copom.projections or not focus.projections:
        return ""

    def label(value: Decimal | None, *, difference: bool = False) -> str:
        """Format a projection or a difference for the comparison table.

        Args:
            value: Projection or calculated difference, if available.
            difference: Display the sign and percentage-point unit.

        Returns:
            Localized value or a dash for unavailable data.
        """
        if value is None:
            return "—"
        number = f"{value:+.2f}" if difference else f"{value:.2f}"
        return number.replace(".", ",") + (" p.p." if difference else "%")

    rows = []
    comparisons = sorted(
        compare_projections(focus, copom),
        key=lambda item: int(item.horizon.split()[-1]),
    )
    for match in comparisons:
        period = (
            f"Ano de {match.horizon}"
            if match.horizon.isdecimal()
            else f"4 trimestres até o {match.horizon}"
        )
        rows.append(
            f"| {period} | {label(match.after)} | {label(match.before)} | "
            f"{label(match.change, difference=True)} |"
        )
    return "\n".join(
        [
            "### Projeções de IPCA por horizonte",
            "",
            "A diferença usa projeções do mesmo período. "
            "O Focus considera as publicações anteriores à decisão.",
            "",
            "| Horizonte | Copom | Focus | Copom − Focus |",
            "| --- | ---: | ---: | ---: |",
            *rows,
            "",
            f"[Ata oficial]({pdf_url}) · "
            f"[Séries anuais do Focus]({focus.url})",
        ]
    )


def dashboard_macro_analysis(
    corpus_path: str,
    meeting: int,
    focus: pd.DataFrame,
    *,
    minutes_ref: ReleaseRef | None = None,
    as_of: date | None = None,
) -> str:
    """Relate the economic assessment in the minutes to prior expectations.

    Args:
        corpus_path: Published generation selected in the panel.
        meeting: Selected Copom meeting number.
        focus: Published Focus collection used by the panel.
        minutes_ref: Catalog reference for the official projections table.
        as_of: Latest Focus publication included by the dashboard filter.

    Returns:
        Macro analysis with official citations and any coverage gap.
    """
    minutes = _minutes_evidence(corpus_path, meeting, integrated=True)
    if isinstance(minutes, str):
        return minutes

    decision = pd.Timestamp(minutes[0].reference_date)
    cutoff = (
        min(decision, pd.Timestamp(as_of) + pd.Timedelta(days=1))
        if as_of is not None
        else decision
    )
    annual = compare_focus(focus, cutoff)
    table = ""
    expectations: tuple[Evidence, ...] = ()
    if not annual.empty:
        annual = annual.loc[
            annual["target_year"].between(decision.year, decision.year + 3)
        ]
        official = dashboard_release(minutes_ref) if minutes_ref else None
        if official and official.projections:
            table = _ipca_comparison(annual, official, minutes[0].url)
            annual_years = {
                item.year
                for item in official.projections
                if item.index == "IPCA" and item.quarter is None
            }
            annual = annual.loc[
                annual["indicator"].ne("IPCA")
                | annual["target_year"].isin(annual_years)
            ]
        expectations = _focus_evidence(annual, first_id=len(minutes) + 1)
    evidence = minutes + expectations
    coverage = load_task_prompt(
        "copom_macro_with_focus"
        if expectations
        else "copom_macro_without_focus"
    )
    agent = LastroAgent(
        lambda _question, resolved: Retrieval(resolved, evidence),
        _create_generator(reasoning=False),
        load_system_prompt("std"),
        Scope(kinds=("ata_copom",), meetings=(meeting,)),
    )
    answer = agent.answer(
        load_task_prompt(
            "copom_macro_analysis",
            meeting=meeting,
            coverage=coverage,
        )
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
        message = (
            "A análise não conseguiu relacionar a ata e o Focus. "
            "Tente novamente."
        )
    elif not expectations and not table:
        message = (
            "O acervo do Focus está sem dados para este recorte. "
            "A análise usa as evidências da ata.\n\n" + answer.markdown()
        )
    else:
        message = answer.markdown()
    return f"{table}\n\n{message}" if table else message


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


def dashboard_meeting_rate(
    number: int | None,
) -> tuple[float | None, float | None]:
    """Read the official decision independently of the indexed minutes.

    Args:
        number: Official meeting number, when already assigned.

    Returns:
        Target Selic and its change against the previous meeting, if available.
    """
    path = history_path(Cfg.SELIC_HISTORY_DIR) if number is not None else None
    if path is None or number is None:
        return None, None
    rates = {
        entry["meeting_number"]: entry["selic"] for entry in read_history(path)
    }
    current, prior = rates.get(number), rates.get(number - 1)
    return (
        current,
        current - prior if current is not None and prior is not None else None,
    )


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
