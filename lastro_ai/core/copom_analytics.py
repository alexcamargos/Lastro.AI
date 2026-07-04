#!/usr/bin/env python
# encoding: utf-8

"""Analise estruturada das atas do Copom para dashboards."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from lastro_ai import config as Cfg


HAWKISH_TERMS = {
    'inflação': 2,
    'expectativas': 2,
    'desancoragem': 4,
    'cautela': 2,
    'contracionista': 3,
    'aperto': 3,
    'elevação': 3,
    'riscos': 2,
    'incerteza': 2,
    'incertezas': 2,
    'resiliência': 2,
    'resiliente': 2,
    'hiato': 1,
    'fiscal': 2,
    'pressões': 2,
    'convergência': 2,
    'meta': 1,
    'vigilante': 3,
}

DOVISH_TERMS = {
    'desinflação': 4,
    'desaceleração': 3,
    'moderação': 3,
    'ociosidade': 3,
    'queda': 2,
    'redução': 3,
    'flexibilização': 4,
    'corte': 3,
    'cortes': 3,
    'acomodação': 2,
    'recuo': 2,
    'arrefecimento': 3,
}

NEUTRAL_TERMS = {
    'balanço de riscos',
    'política monetária',
    'selic',
    'atividade econômica',
    'mercado de trabalho',
    'crédito',
    'câmbio',
    'commodities',
    'unanimidade',
    'próxima reunião',
}

GUIDANCE_PATTERNS = (
    'próxima reunião',
    'proxima reuniao',
    'passos futuros',
    'calibração',
    'calibracao',
    'magnitude',
    'serenidade',
    'cautela',
    'vigilante',
)

SCENARIO_LABELS = (
    'Manter taxa',
    'Reduzir 0,25 p.p.',
    'Reduzir 0,50 p.p.',
    'Elevar 0,25 p.p.',
    'Elevar 0,50 p.p.',
)


@dataclass
class CopomMeetingAnalysis:
    meeting_number: int
    reference_date: str
    source: str
    pages: int
    selic: float | None
    selic_change: float | None
    decision: str
    sentiment_score: float
    sentiment_label: str
    hawkish_hits: int
    dovish_hits: int
    neutral_hits: int
    forward_guidance: str
    risk_balance: str
    scenarios: dict[str, float]
    top_scenario: str
    vocabulary: dict[str, int]


def load_copom_analyses(force_refresh: bool = False) -> list[dict[str, Any]]:
    """Carrega analises persistidas ou as reconstrói a partir do vector store."""

    output_path = Cfg.ANALYTICS_DIR / 'copom_analyses.jsonl'
    source_path = Cfg.VECTOR_STORE_DIR / Cfg.VECTOR_STORE_DOCS_JSONL_NAME

    if (
        not force_refresh
        and output_path.exists()
        and source_path.exists()
        and output_path.stat().st_mtime_ns >= source_path.stat().st_mtime_ns
    ):
        return _read_jsonl(output_path)

    analyses = build_copom_analyses()
    save_copom_analyses(analyses, output_path)
    return [asdict(item) for item in analyses]


def build_copom_analyses() -> list[CopomMeetingAnalysis]:
    """Monta uma serie historica analitica a partir dos chunks das atas."""

    docs_path = Cfg.VECTOR_STORE_DIR / Cfg.VECTOR_STORE_DOCS_JSONL_NAME
    if not docs_path.exists():
        logger.warning(f'Arquivo de documentos vetoriais nao encontrado: {docs_path}')
        return []

    meetings: dict[int, dict[str, Any]] = defaultdict(
        lambda: {'chunks': [], 'pages': set(), 'source': '', 'reference_date': ''}
    )

    for payload in _read_jsonl(docs_path):
        metadata = payload.get('metadata', {}) or {}
        if metadata.get('document_type') != 'ata_copom':
            continue

        meeting_number = metadata.get('meeting_number')
        if not meeting_number:
            meeting_number = _meeting_from_source(metadata.get('source', ''))
        if not meeting_number:
            continue

        meeting = meetings[int(meeting_number)]
        meeting['chunks'].append(payload.get('page_content', ''))
        meeting['pages'].add(metadata.get('page'))
        meeting['source'] = metadata.get('source', meeting['source'])
        meeting['reference_date'] = metadata.get('reference_date', meeting['reference_date'])

    analyses = []
    previous_selic: float | None = None
    for meeting_number in sorted(meetings):
        meeting = meetings[meeting_number]
        text = '\n'.join(chunk for chunk in meeting['chunks'] if chunk)
        selic = _extract_selic(text)
        selic_change = None if previous_selic is None or selic is None else round(selic - previous_selic, 2)
        decision = _decision_from_change(selic_change)

        analysis = _analyze_meeting(
            meeting_number=meeting_number,
            reference_date=meeting['reference_date'],
            source=meeting['source'],
            pages=len([page for page in meeting['pages'] if page is not None]),
            text=text,
            selic=selic,
            selic_change=selic_change,
            decision=decision,
        )
        analyses.append(analysis)

        if selic is not None:
            previous_selic = selic

    return analyses


def save_copom_analyses(analyses: list[CopomMeetingAnalysis], output_path: Path | None = None) -> None:
    """Persiste as analises em JSONL."""

    output_path = output_path or Cfg.ANALYTICS_DIR / 'copom_analyses.jsonl'
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as file:
        for analysis in analyses:
            file.write(json.dumps(asdict(analysis), ensure_ascii=False) + '\n')


def vocabulary_summary(analyses: list[dict[str, Any]], limit: int = 50) -> list[dict[str, Any]]:
    """Agrega frequencia e classificacao do vocabulario monitorado."""

    counter: Counter[str] = Counter()
    meeting_counter: Counter[str] = Counter()
    for analysis in analyses:
        vocab = analysis.get('vocabulary', {}) or {}
        counter.update(vocab)
        for term, count in vocab.items():
            if count:
                meeting_counter[term] += 1

    rows = []
    for term, count in counter.most_common(limit):
        rows.append(
            {
                'termo': term,
                'classe': _term_class(term),
                'ocorrencias': count,
                'atas': meeting_counter[term],
            }
        )
    return rows


def backtest_rows(analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compara o cenario previsto por uma ata com a decisao da reuniao seguinte."""

    rows = []
    ordered = sorted(analyses, key=lambda item: item.get('meeting_number') or 0)
    for previous, current in zip(ordered, ordered[1:]):
        predicted = previous.get('top_scenario', '')
        actual = current.get('decision', '')
        if not predicted or actual == 'Sem comparação':
            continue

        rows.append(
            {
                'reuniao_prevista': current.get('meeting_number'),
                'data': current.get('reference_date'),
                'previsto_na_ata_anterior': predicted,
                'decisao_efetiva': actual,
                'acertou': predicted == actual,
            }
        )
    return rows


def _analyze_meeting(
    meeting_number: int,
    reference_date: str,
    source: str,
    pages: int,
    text: str,
    selic: float | None,
    selic_change: float | None,
    decision: str,
) -> CopomMeetingAnalysis:
    vocabulary = _count_vocabulary(text)
    hawkish_hits = sum(vocabulary.get(term, 0) * weight for term, weight in HAWKISH_TERMS.items())
    dovish_hits = sum(vocabulary.get(term, 0) * weight for term, weight in DOVISH_TERMS.items())
    neutral_hits = sum(vocabulary.get(term, 0) for term in NEUTRAL_TERMS)
    sentiment_score = _sentiment_score(hawkish_hits, dovish_hits)
    sentiment_label = _sentiment_label(sentiment_score)
    scenarios = _scenario_probabilities(sentiment_score, selic, text)
    top_scenario = max(scenarios.items(), key=lambda item: item[1])[0]

    return CopomMeetingAnalysis(
        meeting_number=meeting_number,
        reference_date=reference_date,
        source=source,
        pages=pages,
        selic=selic,
        selic_change=selic_change,
        decision=decision,
        sentiment_score=sentiment_score,
        sentiment_label=sentiment_label,
        hawkish_hits=hawkish_hits,
        dovish_hits=dovish_hits,
        neutral_hits=neutral_hits,
        forward_guidance=_extract_forward_guidance(text),
        risk_balance=_extract_risk_balance(text),
        scenarios=scenarios,
        top_scenario=top_scenario,
        vocabulary=vocabulary,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding='utf-8') as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _meeting_from_source(source: str) -> int | None:
    match = re.search(r'copom(?P<meeting>\d+)-not', Path(source).name.casefold())
    return int(match.group('meeting')) if match else None


def _extract_selic(text: str) -> float | None:
    candidates = []
    for match in re.finditer(r'(?i)(?:selic|taxa básica|taxa basica).{0,120}?(\d{1,2},\d{1,2})\s*%', text):
        candidates.append(float(match.group(1).replace(',', '.')))
    if candidates:
        return candidates[-1]

    generic = re.findall(r'(\d{1,2},\d{1,2})\s*%\s*a\.a\.', text, flags=re.IGNORECASE)
    return float(generic[-1].replace(',', '.')) if generic else None


def _decision_from_change(change: float | None) -> str:
    if change is None:
        return 'Sem comparação'
    if abs(change) < 0.01:
        return 'Manter taxa'
    direction = 'Elevar' if change > 0 else 'Reduzir'
    magnitude = abs(change)
    if magnitude <= 0.375:
        return f'{direction} 0,25 p.p.'
    if magnitude <= 0.75:
        return f'{direction} 0,50 p.p.'
    return f'{direction} {magnitude:.2f} p.p.'.replace('.', ',')


def _count_vocabulary(text: str) -> dict[str, int]:
    normalized = text.casefold()
    terms = set(HAWKISH_TERMS) | set(DOVISH_TERMS) | NEUTRAL_TERMS
    counts = {}
    for term in terms:
        pattern = r'(?<!\w)' + re.escape(term.casefold()) + r'(?!\w)'
        count = len(re.findall(pattern, normalized))
        if count:
            counts[term] = count
    return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True))


def _term_class(term: str) -> str:
    if term in HAWKISH_TERMS:
        return 'hawkish'
    if term in DOVISH_TERMS:
        return 'dovish'
    return 'neutro'


def _sentiment_score(hawkish_hits: int, dovish_hits: int) -> float:
    total = hawkish_hits + dovish_hits
    if total == 0:
        return 0.0
    raw = (hawkish_hits - dovish_hits) / total
    confidence = min(1.0, math.log1p(total) / 6)
    return round(raw * confidence, 3)


def _sentiment_label(score: float) -> str:
    if score >= 0.12:
        return 'hawkish'
    if score <= -0.12:
        return 'dovish'
    return 'neutro'


def _scenario_probabilities(score: float, selic: float | None, text: str) -> dict[str, float]:
    maintain = 48.0
    cut_25 = 20.0
    cut_50 = 8.0
    hike_25 = 18.0
    hike_50 = 6.0

    if score >= 0.18:
        hike_25 += 22 * score
        hike_50 += 10 * score
        cut_25 -= 12 * score
    elif score <= -0.18:
        cut_25 += 24 * abs(score)
        cut_50 += 12 * abs(score)
        hike_25 -= 12 * abs(score)

    normalized_text = text.casefold()
    if 'cautela' in normalized_text or 'serenidade' in normalized_text:
        maintain += 6
    if selic and selic >= 12 and score < 0.25:
        cut_25 += 5
    if 'desancoragem' in normalized_text:
        hike_25 += 5
        maintain += 3
    if 'desinflação' in normalized_text:
        cut_25 += 4

    values = [max(0.0, item) for item in [maintain, cut_25, cut_50, hike_25, hike_50]]
    total = sum(values) or 1
    return {label: round(value / total * 100, 1) for label, value in zip(SCENARIO_LABELS, values)}


def _extract_forward_guidance(text: str) -> str:
    sentences = _sentences(text)
    matches = [
        sentence for sentence in sentences
        if any(pattern in sentence.casefold() for pattern in GUIDANCE_PATTERNS)
    ]
    return ' '.join(matches[-2:])[:900] if matches else 'Forward guidance não identificado automaticamente.'


def _extract_risk_balance(text: str) -> str:
    sentences = _sentences(text)
    matches = [sentence for sentence in sentences if 'balanço de riscos' in sentence.casefold()]
    return ' '.join(matches[-2:])[:900] if matches else 'Balanço de riscos não identificado automaticamente.'


def _sentences(text: str) -> list[str]:
    normalized = re.sub(r'\s+', ' ', text).strip()
    return [item.strip() for item in re.split(r'(?<=[.!?])\s+', normalized) if len(item.strip()) > 40]
