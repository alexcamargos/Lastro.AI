"""BCB publication catalog and immutable PDF acquisition."""

import hashlib
import json
import os
import re
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urljoin, urlsplit

import requests
from filelock import FileLock
from loguru import logger

from lastro_ai import config as Cfg
from lastro_ai.api.corpus import RawDocument, Source

_REPORT = re.compile(
    r"/content/ri/relatorioinflacao/(?P<period>\d{6})/"
    r"(?P<kind>rpm|ri)(?P=period)p\.pdf",
    re.I,
)
_MINUTES = re.compile(
    r"/content/copom/atascopom/copom(?P<number>\d+)"
    r"-not(?P<day>\d{8})(?P=number)\.pdf",
    re.I,
)


def source_for_url(url: str) -> Source:
    """Resolve an official BCB PDF URL to a catalog identity.

    Args:
        url: Canonical PDF URL.

    Returns:
        A supported report edition or Copom meeting.

    Raises:
        ValueError: The origin or path is outside the supported catalog.
    """
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() not in {"bcb.gov.br", "www.bcb.gov.br"}
        or parsed.query
        or (parsed.fragment and not re.fullmatch(r"page=\d+", parsed.fragment))
    ):
        raise ValueError("Use a URL canônica HTTPS do Banco Central.")
    url = parsed._replace(netloc="www.bcb.gov.br", fragment="").geturl()
    report = _REPORT.fullmatch(parsed.path)
    if report:
        kind = report["kind"].lower()
        period = datetime.strptime(report["period"], "%Y%m").strftime("%Y-%m")
        return Source(f"{kind}-{period}", kind, period, url)
    minutes = _MINUTES.fullmatch(parsed.path)
    if minutes:
        meeting = int(minutes["number"])
        day = datetime.strptime(minutes["day"], "%Y%m%d").date()
        return Source(f"copom-{meeting}", "ata_copom", str(day), url, meeting)
    raise ValueError(f"URL sem edição de RI, RPM ou ata reconhecida: {url}")


def download_report(
    url: str,
    save_path: Path,
    timeout: tuple[int, int] = Cfg.DOWNLOAD_TIMEOUT,
    chunk_size: int = Cfg.DOWNLOAD_CHUNK_SIZE,
) -> Path:
    """Expose the destination only after a complete official PDF transfer.

    Args:
        url: Canonical BCB PDF URL.
        save_path: Final destination.
        timeout: Connection and read timeouts.
        chunk_size: Download buffer size.

    Returns:
        Path to the downloaded PDF.

    Raises:
        ValueError: The origin, HTTP redirect or PDF is invalid.
    """
    url = source_for_url(url).url
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=save_path.parent) as directory:
        pending = Path(directory) / "download.pdf"
        with requests.get(
            url, timeout=timeout, stream=True, allow_redirects=False
        ) as response:
            response.raise_for_status()
            if response.status_code in {301, 302, 303, 307, 308}:
                raise ValueError(f"Redirecionamento ao baixar {url}.")
            with pending.open("wb") as output:
                for block in response.iter_content(chunk_size=chunk_size):
                    output.write(block)
        with pending.open("rb") as downloaded:
            header = downloaded.read(5)
            downloaded.seek(max(pending.stat().st_size - 4096, 0))
            if header != b"%PDF-" or b"%%EOF" not in downloaded.read():
                raise ValueError(f"PDF incompleto ou inválido: {url}")
        os.replace(pending, save_path)
    return save_path


def archive_document(
    source: Source,
    root: Path,
    reuse_archived: bool = False,
) -> RawDocument:
    """Archive a PDF under its SHA-256 and preserve the collection receipt.

    Args:
        source: Catalog entry to acquire.
        root: Directory for immutable acquisitions.
        reuse_archived: Reuse bytes of a previously archived edition.

    Returns:
        Path and metadata of the acquired PDF.
    """
    canonical = source_for_url(source.url)
    if (
        canonical.document_id != source.document_id
        or canonical.document_type != source.document_type
        or not re.fullmatch(r"\d{4}-\d{2}(?:-\d{2})?", source.reference_date)
    ):
        raise ValueError(f"Identidade divergente para {source.url}.")
    filename = Path(urlsplit(source.url).path).name
    edition = (
        root
        / "bcb"
        / source.document_type
        / source.reference_date[:4]
        / source.document_id
    )
    if reuse_archived:
        versions = [
            (path, json.loads(path.read_text(encoding="utf-8")))
            for path in edition.glob("*/source.json")
        ]
        if versions:
            path, receipt = max(
                versions, key=lambda item: item[1]["collected_at"]
            )
            return RawDocument(
                source,
                path.parent / filename,
                receipt["sha256"],
                receipt["collected_at"],
            )
    edition.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=edition) as directory:
        pending = download_report(source.url, Path(directory) / filename)
        digest = hashlib.sha256(pending.read_bytes()).hexdigest()
        version = edition / digest
        version.mkdir(exist_ok=True)
        pdf_path = version / filename
        receipt = version / "source.json"
        with FileLock(version / ".archive.lock"):
            collected = datetime.now(UTC).isoformat()
            if receipt.exists():
                saved = json.loads(receipt.read_text("utf-8"))
                collected = saved["collected_at"]
            else:
                if not pdf_path.exists():
                    os.replace(pending, pdf_path)
                metadata = {
                    **asdict(source),
                    "sha256": digest,
                    "collected_at": collected,
                    "filename": filename,
                }
                staged = Path(directory) / "source.json"
                staged.write_text(json.dumps(metadata), encoding="utf-8")
                os.replace(staged, receipt)
    return RawDocument(source, pdf_path, digest, collected)


def report_sources(years: int) -> list[Source]:
    """List candidate quarterly editions in a rolling calendar period.

    Args:
        years: Lookback in calendar years, zero for the current year.

    Returns:
        Candidate report editions.

    Raises:
        ValueError: The lookback is negative.
    """
    if years < 0:
        raise ValueError("Use um período de zero anos ou mais.")
    today = date.today()
    start = (today.year - years, today.month if years else 1)
    sources = []
    for year in range(start[0], today.year + 1):
        kind = "ri" if year <= 2024 else "rpm"
        for month in (3, 6, 9, 12):
            if start <= (year, month) <= (today.year, today.month):
                period = f"{year}{month:02d}"
                url = f"{Cfg.BASE_REPORT_URL}{period}/{kind}{period}p.pdf"
                sources.append(source_for_url(url))
    return sources


def list_copom_minutes(
    start_year: int = Cfg.COPOM_MINUTES_DEFAULT_START_YEAR,
    end_year: int | None = None,
) -> list[Source]:
    """Read the official minutes catalog for the requested years.

    Args:
        start_year: First year to include.
        end_year: Last year, defaulting to the current year.

    Returns:
        Published and identifiable minutes sorted by meeting date.

    Raises:
        ValueError: The range or payload is invalid.
    """
    end_year = date.today().year if end_year is None else end_year
    if end_year < start_year:
        raise ValueError("O ano final antecede o ano inicial.")
    with requests.get(
        Cfg.COPOM_MINUTES_LIST_URL,
        params={
            "quantidade": str(Cfg.COPOM_MINUTES_FETCH_LIMIT),
            "filtro": "",
        },
        timeout=Cfg.DOWNLOAD_TIMEOUT,
    ) as response:
        response.raise_for_status()
        payload = response.json()
    entries = payload.get("conteudo") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError("A API de atas não retornou um catálogo.")
    by_id = {}
    for item in entries:
        if not item.get("DataReferencia") or not item.get("Url"):
            continue
        reference = date.fromisoformat(item["DataReferencia"][:10])
        if start_year <= reference.year <= end_year:
            url = urljoin(Cfg.BCB_BASE_URL, item["Url"])
            source = source_for_url(url)
            published = item.get("DataPublicacao")
            by_id[source.document_id] = Source(
                source.document_id,
                source.document_type,
                str(reference),
                source.url,
                source.meeting_number,
                published[:10] if published else None,
            )
    return sorted(by_id.values(), key=lambda item: item.reference_date)


def known_sources(root: Path) -> list[Source]:
    """Recover previously archived identities and recognize legacy names.

    Args:
        root: Base directory of the raw catalog.

    Returns:
        Official editions eligible for a rebuild.
    """
    sources = {}
    for path in sorted(root.glob("*.pdf")):
        match = re.fullmatch(r"(?:rpm|ri)(\d{6})p\.pdf", path.name, re.I)
        url = (
            f"{Cfg.BASE_REPORT_URL}{match[1]}/{path.name}"
            if match
            else f"{Cfg.BCB_BASE_URL}/content/copom/atascopom/{path.name}"
        )
        try:
            source = source_for_url(url)
        except ValueError as error:
            logger.warning("PDF legado ignorado, {}: {}", path.name, error)
            continue
        sources[source.document_id] = source
    receipts = (
        receipt
        for document_type in ("ata_copom", "ri", "rpm")
        for receipt in (root / "bcb" / document_type).glob("*/*/*/source.json")
    )
    for receipt in sorted(receipts):
        data = json.loads(receipt.read_text(encoding="utf-8"))
        source = Source(
            **{key: data.get(key) for key in Source.__annotations__}
        )
        sources[source.document_id] = source
    return list(sources.values())
