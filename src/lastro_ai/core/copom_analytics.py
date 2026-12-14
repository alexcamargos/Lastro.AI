"""Analyze normalized minutes against the official Selic target history."""

import re
import tomllib
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from importlib.resources import files
from typing import Any

from langchain_core.documents import Document

from lastro_ai.api.copom import LexicalTone

_LEXICON_FILE = "copom.toml"
_NEGATION_PREFIX = (
    r"(?:sem|ausência de|não há|não houve|não se observam?) "
    r"(?:(?:[ao]s?|um|uma) )?"
)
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
_SENTENCE_BREAK = re.compile(
    r"(?<!\ba\.)(?<=[.!?])\s+(?:\d{1,2}\.\s+)?(?=[A-ZÀ-Ú])"
)
_PAGE_HEADER = re.compile(
    r"\A(?:\d+ª Reunião\s+COPOM\s+[^\n]+|"
    r"(?P<legacy>Banco Central do Brasil \d+ª Reunião do Copom))\s*",
    re.I,
)
_POLICY_SECTION = re.compile(
    r"(?im)^[CD]\)[ \t]*(?:discussão sobre a condução|decisão de política)"
    r"[^\n]*$"
)
_AFTER_POLICY = re.compile(
    r"(?im)^(?:[E-Z]\)[ \t]|notas? de rodapé|informações da reunião)"
)
_READING_TOPICS = (
    (
        "Decisão e votação",
        r"(?:\bdecidi(?:u|ram)\b.{0,180}\b(?:selic|taxa básica))"
        r"|(?:\bvotaram (?:pela|por essa|por esta)\b.{0,40}\bdecisão\b)",
        "Como o Copom justificou a decisão sobre a Selic na {meeting} "
        "e como foi a votação?",
    ),
    (
        "Inflação e expectativas",
        r"\b(?:expectativas de inflação|projeções de inflação|"
        r"inflação (?:cheia|ao consumidor)|pesquisa focus)\b",
        "O que a ata da {meeting} diz sobre inflação e expectativas do Focus?",
    ),
    (
        "Atividade e emprego",
        r"\b(?:atividade econômica|mercado de trabalho)\b",
        "Qual foi a avaliação do Copom sobre atividade e emprego na "
        "{meeting}?",
    ),
    (
        "Cenário externo",
        r"\b(?:cenário externo|ambiente externo|economias avançadas)\b",
        "Quais fatores externos entraram na avaliação da {meeting}?",
    ),
    (
        "Riscos para a inflação",
        r"\b(?:riscos? de (?:alta|baixa)|riscos? (?:altistas?|baixistas?)|"
        r"balanço de riscos|assimetria (?:altista|baixista))\b",
        "Quais riscos de alta e de baixa para a inflação o Copom destacou "
        "na {meeting}?",
    ),
    (
        "Orientação para os próximos passos",
        r"\b(?:próxim[oa]s? (?:reuni(?:ão|ões)|passos?)|passos futuros|"
        r"ajustes? futuros?|estratégia em curso|manutenção.{0,90}"
        r"período (?:prolongado|suficientemente)|poderá retomar|"
        r"seguirá acompanhando|continuará acompanhando)\b",
        "O que o Copom sinalizou sobre os próximos passos na {meeting} "
        "e de quais condições eles dependiam?",
    ),
)
_MACRO_CONTEXT = (
    r"\b(?:pesquisa Focus|apuradas pel[oa] Focus)\b",
    r"\b(?:projeções? (?:do Copom |de inflação )?no cenário de referência|"
    r"cenário de referência.{0,70}(?:IPCA|inflação))\b",
    r"\b(?:política fiscal|disciplina fiscal|"
    r"dívida pública|arcabouço fiscal)\b",
    r"\b(?:depreciação cambial|taxa de câmbio|repasse cambial)\b",
    r"\briscos? de alta\b",
    r"\briscos? de baixa\b",
)


@dataclass(frozen=True)
class CopomLexicon:
    """Store weighted expressions and neutral vocabulary for one analysis."""

    hawkish: dict[str, int]
    dovish: dict[str, int]
    neutral: tuple[str, ...]
    neutral_threshold: float
    guidance_patterns: dict[str, re.Pattern[str]]


def copom_lexicon_source() -> bytes:
    """Read the packaged lexicon without caching edits across reruns.

    Returns:
        TOML bytes that identify this version of the lexicon.
    """
    return files("lastro_ai").joinpath("lexicons", _LEXICON_FILE).read_bytes()


def _normalized_expression(text: str) -> str:
    """Normalize case, Unicode composition and layout whitespace.

    Args:
        text: Minutes excerpt or monitored expression.

    Returns:
        Text suitable for literal matching.
    """
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _compile_guidance(
    rules: object,
) -> dict[str, re.Pattern[str]]:
    """Compile the rules for identifying forward guidance.

    Args:
        rules: Parsed TOML table with a list of expressions per label.

    Returns:
        Case-insensitive patterns indexed by guidance type.

    Raises:
        ValueError: The table or a regular expression is invalid.
    """
    expected = {
        "easing",
        "tightening",
        "conditional_tightening",
        "hold",
        "repeat_adjustment",
        "open",
    }
    if not isinstance(rules, dict) or rules.keys() != expected:
        raise ValueError(f"Seção [guidance] inválida em {_LEXICON_FILE}")
    compiled = {}
    for kind, patterns in rules.items():
        if (
            not isinstance(patterns, list)
            or not patterns
            or not all(
                isinstance(rule, str) and rule.strip() for rule in patterns
            )
        ):
            raise ValueError(f"Regras de orientação inválidas para {kind!r}")
        try:
            compiled[kind] = re.compile("|".join(patterns), re.IGNORECASE)
        except re.error as error:
            raise ValueError(
                f"Expressão inválida em [guidance].{kind}"
            ) from error
    return compiled


def load_copom_lexicon(source: bytes | None = None) -> CopomLexicon:
    """Validate the lexicon before scoring or aggregating any minutes.

    Args:
        source: Pinned TOML bytes, or the packaged file when omitted.

    Returns:
        Lexicon used for the current analysis.

    Raises:
        ValueError: The file has invalid syntax, terms, weights or threshold.
    """
    if source is None:
        source = copom_lexicon_source()
    try:
        data = tomllib.loads(source.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ValueError(
            f"Léxico {_LEXICON_FILE} inválido: {error}"
        ) from error
    sections = {"scoring", "hawkish", "dovish", "neutral"}
    if data.keys() not in (sections, sections | {"guidance"}):
        raise ValueError(f"Seções inválidas no léxico {_LEXICON_FILE}")
    scoring = data["scoring"]
    if isinstance(scoring, dict) and scoring.keys() == {"neutral_threshold"}:
        threshold = scoring["neutral_threshold"]
    else:
        raise ValueError(f"Seção [scoring] inválida em {_LEXICON_FILE}")
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError(f"Limiar neutro inválido em {_LEXICON_FILE}")

    for group in ("hawkish", "dovish"):
        weights = data[group]
        if not isinstance(weights, dict) or not weights:
            raise ValueError(f"Seção [{group}] inválida em {_LEXICON_FILE}")
        for term, weight in weights.items():
            if type(weight) is not int or weight <= 0:
                raise ValueError(f"Peso inválido para {term!r} em [{group}]")
    neutral = data["neutral"]
    if not isinstance(neutral, dict) or neutral.keys() != {"terms"}:
        raise ValueError(f"Seção [neutral] inválida em {_LEXICON_FILE}")
    terms = neutral["terms"]
    if not isinstance(terms, list) or not terms:
        raise ValueError(f"Seção [neutral] sem termos em {_LEXICON_FILE}")
    all_terms = [*data["hawkish"], *data["dovish"], *terms]
    seen: set[str] = set()
    for term in all_terms:
        if (
            not isinstance(term, str)
            or not term
            or term != _normalized_expression(term)
            or not term[0].isalnum()
            or not term[-1].isalnum()
            or term in seen
        ):
            raise ValueError(f"Termo inválido ou repetido: {term!r}")
        seen.add(term)
    return CopomLexicon(
        data["hawkish"],
        data["dovish"],
        tuple(terms),
        float(threshold),
        _compile_guidance(data["guidance"]) if "guidance" in data else {},
    )


def copom_page_has_reading_order(page: Document) -> bool:
    """Check whether a page uses a supported reading order.

    Args:
        page: Published physical page of the minutes.

    Returns:
        Whether the page can be used for excerpts and summaries.
    """
    header = _PAGE_HEADER.match(page.page_content)
    return not (
        page.metadata["page"] > 2
        and header is not None
        and header.group("legacy")
        and page.metadata.get("extraction_version", 1) < 2
    )


def _page_sentences(
    pages: list[Document], *, policy_only: bool = False
) -> list[tuple[str, int]]:
    """Read complete sentences with their PDF page numbers.

    Args:
        pages: Physical pages ordered by page number.
        policy_only: Read only policy deliberation and decision sections.

    Returns:
        Sentences with normalized whitespace and original page numbers.
    """
    sentences = []
    in_policy = not policy_only
    for page in pages:
        text = _PAGE_HEADER.sub("", page.page_content)
        if "Horário" in text and "Presentes:" in text:
            continue
        if not in_policy:
            start = _POLICY_SECTION.search(text)
            if start is None:
                continue
            text = text[start.end() :]
            in_policy = True
        end = _AFTER_POLICY.search(text) if policy_only else None
        if end is not None:
            text = text[: end.start()]
        text = re.sub(
            r"(?m)^(?:[A-D]\) .*|\d+\s*(?:bcb\.gov\.br)?)$", "", text
        )
        blocks = re.split(r"\n\s*\n|(?m:^\d{1,2}\.\s+)(?=[A-ZÀ-Ú])", text)
        for block in blocks:
            paragraph = re.sub(r"\s+", " ", block).strip()
            for sentence in _SENTENCE_BREAK.split(paragraph):
                if len(sentence) >= 45 and sentence.endswith("."):
                    sentences.append((sentence, page.metadata["page"]))
        if end is not None:
            break
    return sentences


def _matching_excerpts(
    sentences: list[tuple[str, int]], pattern: str | re.Pattern[str]
) -> list[tuple[str, int]]:
    """Find bounded excerpts around matching terms.

    Args:
        sentences: Normalized sentences with their PDF page numbers.
        pattern: Expression for the topic to find.

    Returns:
        Excerpts in document order with their page numbers.
    """
    matches = []
    compiled = (
        re.compile(pattern, re.I) if isinstance(pattern, str) else pattern
    )
    for sentence, page in sentences:
        match = compiled.search(sentence)
        if match is None:
            continue
        excerpt = sentence
        if len(sentence) > 600:
            start = sentence.rfind(" ", 0, max(match.start() - 80, 0))
            end = sentence.find(" ", max(start + 530, match.end()))
            excerpt = sentence[start + 1 : end if end >= 0 else None]
            if start >= 0:
                excerpt = "… " + excerpt
            if end >= 0:
                excerpt += " …"
        matches.append((excerpt, page))
    return matches


def _direction_for_next_steps(
    pages: list[Document],
    change: Decimal | None,
    patterns: dict[str, re.Pattern[str]],
) -> tuple[str, list[tuple[str, int]]]:
    """Find policy guidance with one cited excerpt per signaled direction.

    Args:
        pages: Published minutes with supported reading order.
        change: Current official rate change to resolve a repeated adjustment.
        patterns: Rules compiled from the configured lexicon.

    Returns:
        Direction label and the supporting excerpts with PDF page numbers.
    """
    if not pages or not patterns:
        return "Leitura indisponível", []
    sentences = _page_sentences(pages, policy_only=True)
    evidence = {
        kind: matches[-1]
        for kind, pattern in patterns.items()
        if (matches := _matching_excerpts(sentences, pattern))
    }
    if change and "repeat_adjustment" in evidence:
        kind = "tightening" if change > 0 else "easing"
        evidence.setdefault(kind, evidence["repeat_adjustment"])
    easing = evidence.get("easing")
    tightening = evidence.get("tightening")
    conditional = evidence.get("conditional_tightening")
    if easing and (opposing := tightening or conditional):
        return "Sinais em direções distintas", list(
            dict.fromkeys((easing, opposing))
        )
    if easing:
        return "Sinal de corte", [easing]
    if tightening:
        return "Sinal de alta", [tightening]
    if hold := evidence.get("hold"):
        return "Sinal de pausa nas altas", [hold]
    if conditional:
        return "Possibilidade de alta", [conditional]
    if evidence.get("open"):
        return "Sem direção explícita", [evidence["open"]]
    return "Direção não identificada", []


def reading_guide(
    meeting: int, pages: list[Document]
) -> tuple[list[dict], list[str]]:
    """Select cited excerpts and prepare follow-up questions for the meeting.

    Args:
        meeting: Copom meeting number.
        pages: Physical pages ordered by page number.

    Returns:
        Topic excerpts and questions for topics covered in the minutes.
    """
    sentences = _page_sentences(pages)
    briefs = []
    questions = []
    for title, pattern, question in _READING_TOPICS:
        matches = _matching_excerpts(sentences, pattern)
        if not matches:
            continue
        if title == "Riscos para a inflação":
            selected = (
                [matches[0], matches[-1]] if len(matches) > 1 else matches
            )
        elif title == "Decisão e votação":
            selected = matches[-2:]
        elif title == "Orientação para os próximos passos":
            selected = matches[-1:]
        else:
            selected = matches[:1]
        briefs.append({"topic": title, "excerpts": selected})
        questions.append(
            question.format(meeting=f"{meeting}ª reunião do Copom")
        )
    if not questions:
        questions.append(
            f"Quais são os destaques da ata da {meeting}ª reunião?"
        )
    return briefs, questions


def macro_context(pages: list[Document]) -> list[tuple[str, int]]:
    """Find evidence on projections, fiscal conditions and risk channels.

    Args:
        pages: Published pages of the selected Copom minutes.

    Returns:
        At most one excerpt per topic.
    """
    sentences = _page_sentences(pages)
    return [
        matches[0]
        for pattern in _MACRO_CONTEXT
        if (matches := _matching_excerpts(sentences, pattern))
    ]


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


def _directional_pattern(lexicon: CopomLexicon) -> re.Pattern[str]:
    """Prioritize specific forms when two matches start at the same word.

    Args:
        lexicon: Weighted expressions for both directions.

    Returns:
        Pattern that marks directly negated expressions for exclusion.
    """
    terms = sorted((*lexicon.hawkish, *lexicon.dovish), key=len, reverse=True)
    alternatives = "|".join(re.escape(term) for term in terms)
    return re.compile(
        rf"\b(?P<negated>{_NEGATION_PREFIX})?(?P<term>{alternatives})\b"
    )


def _vocabulary(
    text: str,
    directional: re.Pattern[str],
    neutral: tuple[str, ...],
) -> dict[str, int]:
    """Count monitored whole words and phrases in one copy of the minutes.

    Args:
        text: Normalized body with no overlapping chunks.
        directional: Pattern for the phrases that contribute to the score.
        neutral: Standalone indicators counted for vocabulary only.

    Returns:
        Nonzero occurrences per monitored expression.
    """
    normalized = _normalized_expression(text)
    counts = Counter(
        match["term"]
        for match in directional.finditer(normalized)
        if match["negated"] is None
    )
    for term in neutral:
        if count := len(re.findall(rf"\b{re.escape(term)}\b", normalized)):
            counts[term] = count
    return dict(counts)


def _tone_label(score: float, threshold: float) -> str:
    """Classify a score using the configured neutral interval.

    Args:
        score: Normalized directional score.
        threshold: Absolute score at which a direction is assigned.

    Returns:
        Hawkish, dovish or neutral classification.
    """
    if score >= threshold:
        return "hawkish"
    if score <= -threshold:
        return "dovish"
    return "neutro"


def _lexical_tone(
    counts: dict[str, int], lexicon: CopomLexicon
) -> LexicalTone:
    """Calculate the weighted score from monitored expressions.

    Args:
        counts: Occurrences per expression after excluding direct negations.
        lexicon: Published weights and neutrality threshold.

    Returns:
        Weighted evidence and its classification on the scale from -1 to +1.
    """
    hawkish = sum(
        counts.get(term, 0) * weight
        for term, weight in lexicon.hawkish.items()
    )
    dovish = sum(
        counts.get(term, 0) * weight for term, weight in lexicon.dovish.items()
    )
    score = (hawkish - dovish) / max(hawkish + dovish, 1)
    return LexicalTone(
        hawkish, dovish, score, _tone_label(score, lexicon.neutral_threshold)
    )


def score_statement(text: str, lexicon: CopomLexicon) -> LexicalTone:
    """Score the normalized prose of one official communiqué.

    Args:
        text: Published body of the statement, excluding tables and markup.
        lexicon: Weights and thresholds shared with the minutes.

    Returns:
        Lexical tone using the same formula as the minutes' lexical score.
    """
    counts = _vocabulary(text, _directional_pattern(lexicon), ())
    return _lexical_tone(counts, lexicon)


def build_copom_analyses(
    pages: list[Document],
    rates: list[dict[str, Any]],
    lexicon: CopomLexicon | None = None,
) -> list[dict[str, Any]]:
    """Join normalized minutes and actual rate targets by meeting number.

    Args:
        pages: Published physical document pages.
        rates: Official rate history with meeting numbers and Selic targets.
        lexicon: Pinned vocabulary, or the packaged default when omitted.

    Returns:
        Dashboard metrics ordered by meeting number.
    """
    lexicon = lexicon if lexicon is not None else load_copom_lexicon()
    directional = _directional_pattern(lexicon)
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
    publications = {
        (row["meeting_number"], row["reference_date"]): row["publication_date"]
        for row in rates
        if row.get("publication_date") and row.get("reference_date")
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
        vocabulary = _vocabulary(text, directional, lexicon.neutral)
        lexical = _lexical_tone(vocabulary, lexicon)
        reading_ready = all(
            copom_page_has_reading_order(page) for page in ordered
        )
        briefs, questions = reading_guide(
            meeting, ordered if reading_ready else []
        )
        guidance_label, guidance_excerpts = _direction_for_next_steps(
            ordered if reading_ready else [],
            change,
            lexicon.guidance_patterns,
        )
        threshold = lexicon.neutral_threshold
        score = lexical.score
        if guidance_label == "Sinal de corte":
            score = min(score, -threshold)
        elif guidance_label in ("Sinal de alta", "Possibilidade de alta"):
            score = max(score, threshold)
        analyses.append(
            {
                "meeting_number": meeting,
                "reference_date": meta["reference_date"],
                "publication_date": (
                    publications.get((meeting, meta["reference_date"]))
                    or meta.get("publication_date")
                ),
                "source": meta["source"],
                "pages": len(ordered),
                "selic": float(rate) if rate is not None else None,
                "document_rate": document_rate,
                "selic_change": float(change) if change is not None else None,
                "decision": _decision_from_change(change),
                "sentiment_score": round(score, 3),
                "lexical_sentiment_score": round(lexical.score, 3),
                "sentiment_label": _tone_label(score, threshold),
                "guidance_label": guidance_label,
                "guidance_excerpts": guidance_excerpts,
                "hawkish_hits": lexical.hawkish,
                "dovish_hits": lexical.dovish,
                "forward_guidance": _matching_sentences(text, GUIDANCE),
                "risk_balance": _matching_sentences(
                    text, ("balanço de riscos",)
                ),
                "vocabulary": vocabulary,
                "briefs": briefs,
                "questions": questions,
                "reading_ready": reading_ready,
            }
        )
    return analyses


def vocabulary_summary(
    analyses: list[dict], lexicon: CopomLexicon | None = None
) -> list[dict]:
    """Aggregate monitored terms by raw count and meeting coverage.

    Args:
        analyses: Per-meeting results.
        lexicon: Vocabulary used by the analyses, or the packaged default.

    Returns:
        Term counts and their lexical classifications.
    """
    lexicon = lexicon if lexicon is not None else load_copom_lexicon()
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
            if term in lexicon.hawkish
            else ("dovish" if term in lexicon.dovish else "neutro"),
            "ocorrencias": count,
            "atas": meetings[term],
        }
        for term, count in totals.most_common()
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
