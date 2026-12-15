"""Collect and publish the Banco Central's agenda and Copom documents."""

import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4
from zoneinfo import ZoneInfo

import requests
from filelock import FileLock, Timeout
from loguru import logger

from lastro_ai import config as Cfg
from lastro_ai.api.copom import (
    Meeting,
    Projection,
    Release,
    ReleaseKind,
    ReleaseRef,
)

_API = f"{Cfg.BCB_BASE_URL}/api/servico/sitebcb"
_CALENDAR = f"{_API}/calendario/anual"
_PLURAL = {"comunicado": "comunicados", "ata": "atas"}
_BRASILIA = ZoneInfo("America/Sao_Paulo")
_SOURCE_ERRORS = (
    OSError,
    requests.RequestException,
    ValueError,
    KeyError,
    TypeError,
    Timeout,
)


def _atomic_write(path: Path, contents: bytes) -> None:
    """Replace a complete file in its own directory.

    Args:
        path: Exact destination of the published bytes.
        contents: Complete replacement contents.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        pending.write_bytes(contents)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def _records(contents: bytes) -> list[dict[str, Any]]:
    """Validate the envelope shared by BCB services.

    Args:
        contents: Raw official response body.

    Returns:
        Records in the official response.

    Raises:
        ValueError: The payload cannot be interpreted as a BCB record list.
    """
    payload = json.loads(contents)
    records = payload.get("conteudo") if isinstance(payload, dict) else None
    if not isinstance(records, list) or any(
        not isinstance(item, dict) for item in records
    ):
        raise ValueError("Formato inesperado na resposta do BCB.")
    return records


def _release_ref(kind: ReleaseKind, row: dict[str, Any]) -> ReleaseRef:
    """Normalize the meeting and publication dates across the two catalogs.

    Args:
        kind: Catalog that supplied the record.
        row: Official catalog or document record.

    Returns:
        Reference to one published communiqué or minutes.

    Raises:
        ValueError: A date or meeting number cannot identify a valid release.
    """
    decision = date.fromisoformat(row["dataReferencia"][:10])
    number = int(row["nroReuniao" if kind == "ata" else "nro_reuniao"])
    publication = (
        date.fromisoformat(row["dataPublicacao"][:10])
        if kind == "ata"
        else decision
    )
    if number < 1 or publication < decision:
        raise ValueError("Número ou datas inválidos na publicação do Copom.")
    return ReleaseRef(
        kind, number, str(decision), str(publication), row["titulo"]
    )


def _local_date(value: str) -> datetime:
    """Convert an agenda timestamp to Brasília civil time.

    Args:
        value: ISO timestamp supplied by the agenda API.

    Returns:
        Timestamp with the Brasília offset applied.

    Raises:
        ValueError: The value has no offset in the official payload.
    """
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise ValueError("Horário do calendário do Copom sem fuso.")
    return moment.astimezone(_BRASILIA)


def _schedule(
    sessions: list[dict[str, Any]], publications: list[dict[str, Any]]
) -> list[Meeting]:
    """Group consecutive official sessions and match their scheduled minutes.

    Args:
        sessions: All-day events from the official Copom meetings agenda.
        publications: Events from the official publication agenda.

    Returns:
        Scheduled meetings without inferred meeting numbers.

    Raises:
        ValueError: The official meetings agenda contains no usable dates.
    """
    days: set[date] = set()
    for item in sessions:
        if not item["evento"].casefold().startswith("reunião"):
            continue
        start = _local_date(item["dataEvento"]).date()
        end = (
            _local_date(item["fimEvento"]).date()
            if item["fimEvento"]
            else start
        )
        if end < start:
            raise ValueError(
                "Data final anterior ao início da reunião do Copom."
            )
        days.update(
            start + timedelta(days=offset)
            for offset in range((end - start).days + 1)
        )
    if not days:
        raise ValueError("Calendário oficial de reuniões do Copom vazio.")
    groups: list[list[date]] = []
    for day in sorted(days):
        if groups and day == groups[-1][-1] + timedelta(days=1):
            groups[-1].append(day)
        else:
            groups.append([day])
    releases = sorted(
        {
            _local_date(item["dataEvento"])
            for item in publications
            if item["evento"].casefold().startswith("ata")
        }
    )
    agenda = []
    for index, group in enumerate(groups):
        last = group[-1]
        following = (
            groups[index + 1][0] if index + 1 < len(groups) else date.max
        )
        candidates = [
            moment for moment in releases if last < moment.date() < following
        ]
        expected = candidates[0].isoformat() if len(candidates) == 1 else None
        agenda.append(
            Meeting(
                str(last),
                first_day=str(group[0]),
                minutes_expected_at=expected,
            )
        )
    return agenda


def release_url(ref: ReleaseRef) -> str:
    """Return the official link for one published release.

    Args:
        ref: Identity of a release listed by the BCB.

    Returns:
        Public reading page for the publication, or the statement archive.
    """
    if ref.kind == "ata":
        day = date.fromisoformat(ref.decision_date)
        return f"{Cfg.BCB_BASE_URL}/publicacoes/atascopom/{day:%d%m%Y}"
    if ref.publication_path and re.fullmatch(
        r"/controleinflacao/comunicadoscopom/\d+", ref.publication_path
    ):
        return f"{Cfg.BCB_BASE_URL}{ref.publication_path}"
    return (
        f"{Cfg.BCB_BASE_URL}/controleinflacao/comunicadoscopom/cronologicos"
        f"#:~:text={ref.number}%C2%AA%20reuni%C3%A3o"
    )


class CopomFeed:
    """Maintain independent publications for the web view and its collector."""

    def __init__(
        self,
        raw: Path,
        interim: Path,
        processed: Path,
        extract: Callable[[ReleaseKind, str, str], Release],
    ) -> None:
        """Connect the data layers and the official document extractor.

        Args:
            raw: Root for immutable API responses and receipts.
            interim: Root for normalized records.
            processed: Root shared by the collector and the dashboard.
            extract: Transform one official document into comparable evidence.
        """
        self._raw = raw / "bcb" / "copom"
        self._interim = interim / "bcb" / "copom"
        self._processed = processed
        self._extract = extract

    def _fetch(
        self, route: str, params: dict[str, str | int], partition: Path
    ) -> list[dict[str, Any]]:
        """Archive and decode a response from a known BCB endpoint.

        Args:
            route: Official service URL.
            params: Service query arguments.
            partition: Source and year in the immutable archive.

        Returns:
            Official records returned by the service.
        """
        with requests.get(route, params=params, timeout=(5, 20)) as response:
            response.raise_for_status()
            contents = response.content
            url = response.url
        sha256 = hashlib.sha256(contents).hexdigest()
        path = self._raw / partition / sha256
        path.mkdir(parents=True, exist_ok=True)
        with FileLock(path / ".archive.lock", timeout=5):
            if not (path / "response.json").exists():
                _atomic_write(path / "response.json", contents)
            if not (path / "source.json").exists():
                metadata = {
                    "url": url,
                    "sha256": sha256,
                    "collected_at": datetime.now(UTC).isoformat(),
                }
                _atomic_write(
                    path / "source.json", json.dumps(metadata).encode()
                )
        return _records(contents)

    def _read(self, relative: Path) -> Any:
        """Open one complete published projection, document, or catalog file.

        Args:
            relative: Record path within the processed layer.

        Returns:
            The normalized record, or None before its first publication.
        """
        path = self._processed / relative
        try:
            return json.loads(path.read_bytes())
        except FileNotFoundError:
            return None

    def _publish(self, relative: Path, value: Any) -> None:
        """Stage validated records and atomically publish changed content.

        Args:
            relative: Record path used in both layers.
            value: Normalized output, ready for analytical consumption.
        """
        contents = json.dumps(value, ensure_ascii=False).encode()
        destination = self._processed / relative
        if destination.exists() and destination.read_bytes() == contents:
            return
        staged = self._interim / relative
        _atomic_write(staged, contents)
        _atomic_write(destination, staged.read_bytes())

    def _refresh_agenda(self, year: int) -> None:
        """Update both official calendar categories together.

        Args:
            year: Current year in Brasília.
        """
        params = {
            "inicioAgenda": f"'{year}-01-01'",
            "fimAgenda": f"'{year + 1}-12-31'",
        }
        sessions = self._fetch(
            _CALENDAR,
            {**params, "lista": "Reuniões do Copom"},
            Path("agenda/reunioes") / str(year),
        )
        releases = self._fetch(
            _CALENDAR,
            {**params, "lista": "Atas e Comunicados do Copom"},
            Path("agenda/publicacoes") / str(year),
        )
        agenda = _schedule(sessions, releases)
        self._publish(Path("agenda.json"), [asdict(item) for item in agenda])

    def _statement_pages(self, year: int) -> dict[tuple[int, str], str]:
        """Index the BCB's human-readable statement pages by meeting.

        Args:
            year: Year of the catalog collection.

        Returns:
            Validated local portal paths by meeting number and date.
        """
        records = self._fetch(
            f"{_API}/comunicadoscopompublicacao/ultimas",
            {"quantidade": 1000, "filtro": ""},
            Path("comunicados/paginas") / str(year),
        )
        pages = {}
        for row in records:
            meeting = re.fullmatch(
                r"(\d+)ª reunião", row.get("Subtitulo") or ""
            )
            path = row.get("LinkPagina") or ""
            day = (row.get("DataReferencia") or "")[:10]
            if (
                meeting
                and day
                and re.fullmatch(
                    r"/controleinflacao/comunicadoscopom/\d+", path
                )
            ):
                try:
                    decision = (
                        date.fromisoformat(day)
                        if "-" in day
                        else datetime.strptime(day, "%d/%m/%Y").date()
                    )
                except ValueError as error:
                    logger.warning(
                        "Data inválida na página do comunicado {}: {}",
                        meeting[1],
                        error,
                    )
                    continue
                pages[int(meeting[1]), decision.isoformat()] = path
        return pages

    def _refresh_catalog(self, kind: ReleaseKind, year: int) -> None:
        """Update one publication type and check its latest two documents.

        Args:
            kind: Official list to collect.
            year: Year of the catalog collection.

        Raises:
            ValueError: The new catalog is empty or internally inconsistent.
        """
        plural = _PLURAL[kind]
        items = self._fetch(
            f"{_API}/copom/{plural}",
            {"quantidade": 1000},
            Path(plural) / "catalogo" / str(year),
        )
        catalog = sorted(
            (_release_ref(kind, item) for item in items),
            key=lambda item: item.number,
        )
        if not catalog or len({item.number for item in catalog}) != len(
            catalog
        ):
            raise ValueError(
                f"Catálogo oficial de {plural} vazio ou duplicado."
            )
        path = Path(f"{plural}.json")
        previous = self._read(path) or []
        if previous and catalog[-1].number < previous[-1]["number"]:
            raise ValueError(f"Catálogo oficial de {plural} regrediu.")
        if kind == "comunicado":
            pages = {
                (item["number"], item["decision_date"]): item[
                    "publication_path"
                ]
                for item in previous
                if item.get("publication_path")
            }
            try:
                pages.update(self._statement_pages(year))
            except _SOURCE_ERRORS as error:
                logger.warning(
                    "Falha ao atualizar páginas dos comunicados: {}", error
                )
            catalog = [
                replace(
                    item,
                    publication_path=pages.get(
                        (item.number, item.decision_date)
                    ),
                )
                for item in catalog
            ]
        self._publish(path, [asdict(item) for item in catalog])
        for item in reversed(catalog[-2:]):
            self.document(item, refresh=True)

    def refresh(self) -> bool:
        """Collect the three feeds without replacing snapshots on failure.

        Returns:
            Whether both catalogs and the calendar refreshed successfully.
        """
        self._processed.mkdir(parents=True, exist_ok=True)
        year = datetime.now(_BRASILIA).year
        healthy = True
        with FileLock(self._processed / ".refresh.lock", timeout=0):
            for label, refresh in (
                (
                    "comunicados",
                    lambda: self._refresh_catalog("comunicado", year),
                ),
                ("atas", lambda: self._refresh_catalog("ata", year)),
                ("calendário", lambda: self._refresh_agenda(year)),
            ):
                try:
                    refresh()
                except _SOURCE_ERRORS as error:
                    logger.warning(
                        "Falha ao atualizar {} do Copom: {}", label, error
                    )
                    healthy = False
        return healthy

    def meetings(self) -> tuple[Meeting, ...]:
        """Merge the published catalogs with the calendar by meeting and date.

        Returns:
            Scheduled and historical meetings ordered by date and number.
        """
        raw_agenda = self._read(Path("agenda.json")) or []
        agenda = {
            item["decision_date"]: Meeting(**item) for item in raw_agenda
        }
        numbered: dict[int, Meeting] = {}
        for plural in ("comunicados", "atas"):
            for item in self._read(Path(f"{plural}.json")) or []:
                ref = ReleaseRef(**item)
                current = numbered.get(ref.number)
                if current is None:
                    scheduled = agenda.pop(
                        ref.decision_date, Meeting(ref.decision_date)
                    )
                    current = replace(scheduled, number=ref.number)
                numbered[ref.number] = (
                    replace(current, minutes=ref)
                    if ref.kind == "ata"
                    else replace(current, statement=ref)
                )
        return tuple(
            sorted(
                (*agenda.values(), *numbered.values()),
                key=lambda item: (item.decision_date, item.number or 0),
            )
        )

    def _fetch_document(self, ref: ReleaseRef) -> Release:
        """Collect the document and validate its identity before extraction.

        Args:
            ref: Previously published catalog entry.

        Returns:
            Comparable evidence from the exact document named by the reference.

        Raises:
            ValueError: The service returned a missing or conflicting edition.
        """
        plural = _PLURAL[ref.kind]
        route = f"{_API}/copom/{plural}_detalhes"
        items = self._fetch(
            route,
            {"nro_reuniao": ref.number},
            Path(plural) / ref.decision_date[:4] / str(ref.number),
        )
        if len(items) != 1:
            raise ValueError(
                f"Documento indisponível na {ref.number}ª reunião."
            )
        actual = _release_ref(ref.kind, items[0])
        if (actual.number, actual.decision_date, actual.published_on) != (
            ref.number,
            ref.decision_date,
            ref.published_on,
        ):
            raise ValueError(
                "As datas ou o número do documento divergem do catálogo."
            )
        url = release_url(ref)
        if ref.kind == "ata":
            html = items[0].get("textoAta")
            pdf_url = items[0].get("urlPdfAta") or ""
            if not html:
                parsed = urlparse(pdf_url)
                if (parsed.scheme, parsed.netloc) == (
                    "https",
                    "www.bcb.gov.br",
                ):
                    return Release(pdf_url)
        else:
            html = items[0].get("textoComunicado")
        if not isinstance(html, str) or not html.strip():
            raise ValueError(
                f"Texto oficial indisponível na {ref.number}ª reunião."
            )
        return self._extract(ref.kind, html, url)

    def document(
        self, ref: ReleaseRef, *, refresh: bool = False
    ) -> Release | None:
        """Load published evidence or collect the selected historical document.

        Args:
            ref: Official release to read.
            refresh: Check the provider again for a correction to this release.

        Returns:
            Evidence, retaining the last verified copy when collection fails.
        """
        relative = (
            Path(_PLURAL[ref.kind])
            / ref.decision_date[:4]
            / f"{ref.number}-{ref.decision_date}-{ref.published_on}.json"
        )
        lock = (self._processed / relative).with_suffix(".lock")
        cached = None
        try:
            saved = self._read(relative)
            if saved:
                cached = Release(
                    release_url(ref)
                    if ref.kind == "comunicado"
                    else saved["url"],
                    tuple(Projection(**item) for item in saved["projections"]),
                    tuple(saved["risks"]),
                    tuple(saved["guidance"]),
                    tuple(saved["projection_notes"]),
                    statement_text=saved.get("statement_text"),
                )
            if (
                cached is not None
                and not refresh
                and (
                    ref.kind != "comunicado"
                    or cached.statement_text is not None
                )
            ):
                return cached
            lock.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(lock, timeout=0):
                release = self._fetch_document(ref)
                self._publish(relative, asdict(release))
                return release
        except _SOURCE_ERRORS as error:
            logger.warning(
                "Falha ao atualizar {} da {}ª reunião: {}",
                ref.kind,
                ref.number,
                error,
            )
            return cached
