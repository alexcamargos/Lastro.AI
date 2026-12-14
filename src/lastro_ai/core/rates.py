"""Acquire and publish the official Copom target-rate history."""

import hashlib
import json
import os
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NotRequired, TypedDict

import requests
from filelock import FileLock
from loguru import logger

from lastro_ai import config as Cfg


class _RateRow(TypedDict):
    """Normalized Copom target-rate entry."""

    meeting_number: int
    reference_date: str
    selic: float
    publication_date: NotRequired[str]


def history_path(root: Path) -> Path | None:
    """Resolve the current immutable Selic history.

    Args:
        root: Processed history root.

    Returns:
        Versioned history file, if a refresh was published.

    Raises:
        ValueError: The version pointer is invalid.
    """
    try:
        checksum = (root / "CURRENT").read_text("ascii").strip()
    except FileNotFoundError:
        return None
    if len(checksum) != 64 or any(
        c not in "0123456789abcdef" for c in checksum
    ):
        raise ValueError("Identificador inválido do histórico Selic.")
    return root / f"{checksum}.json"


def _publish_file(path: Path, data: bytes) -> None:
    """Replace one file atomically on the same filesystem.

    Args:
        path: Destination.
        data: Complete file contents.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_bytes(data)
        os.replace(pending, path)


def read_history(path: Path) -> list[dict]:
    """Verify and decode a published Selic target history.

    Args:
        path: Content-addressed processed history file.

    Returns:
        Official rates and meeting dates.

    Raises:
        ValueError: The bytes do not match the published version.
    """
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != path.stem:
        raise ValueError("Falha de integridade no histórico oficial da Selic.")
    return json.loads(data)


def _archive_response(root: Path, url: str, contents: bytes) -> None:
    """Record the original payload without rewriting existing receipts.

    Args:
        root: Raw archive for the source.
        url: Official source of the payload.
        contents: Unmodified response body.
    """
    digest = hashlib.sha256(contents).hexdigest()
    archive = root / digest
    archive.mkdir(parents=True, exist_ok=True)
    response = archive / "response.json"
    receipt = archive / "source.json"
    with FileLock(archive / ".archive.lock"):
        if not response.exists():
            _publish_file(response, contents)
        if not receipt.exists():
            metadata = {
                "url": url,
                "sha256": digest,
                "collected_at": datetime.now(UTC).isoformat(),
            }
            _publish_file(receipt, json.dumps(metadata).encode("utf-8"))


def _minutes_dates(raw: Path) -> dict[tuple[int, str], str]:
    """Read official dates of publication by meeting number and decision date.

    Args:
        raw: Raw data root.

    Returns:
        Verified publication dates for the available minutes.

    Raises:
        ValueError: The catalog contains no usable publication dates.
    """
    url = Cfg.COPOM_MINUTES_DATES_URL
    with requests.get(url, timeout=Cfg.DOWNLOAD_TIMEOUT) as response:
        response.raise_for_status()
        contents = response.content
    _archive_response(raw / "bcb" / "copom" / "atas", url, contents)
    payload = json.loads(contents)
    records = payload.get("conteudo") if isinstance(payload, dict) else None
    dates = {}
    for item in records if isinstance(records, list) else []:
        number = item.get("nroReuniao")
        reference = item.get("dataReferencia")
        publication = item.get("dataPublicacao")
        if number and reference and publication:
            decision = date.fromisoformat(reference[:10])
            published = date.fromisoformat(publication[:10])
            if published >= decision:
                dates[(int(number), decision.isoformat())] = (
                    published.isoformat()
                )
    if not dates:
        raise ValueError("Catálogo do Copom sem datas de publicação.")
    return dates


def refresh_history(raw: Path, interim: Path, processed: Path) -> int:
    """Persist the official payload and publish its normalized history.

    Args:
        raw: Immutable archive root.
        interim: Normalized staging root.
        processed: Processed rate history root.

    Returns:
        Number of meetings with an official Selic target.

    Raises:
        ValueError: The source response contains no valid history.
    """
    with requests.get(
        Cfg.COPOM_RATE_HISTORY_URL,
        timeout=Cfg.DOWNLOAD_TIMEOUT,
    ) as response:
        response.raise_for_status()
        contents = response.content
    payload = json.loads(contents)
    records = payload.get("conteudo") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError("Formato inesperado no histórico oficial da Selic.")
    history: dict[int, _RateRow] = {}
    for item in records:
        number = item.get("NumeroReuniaoCopom")
        reference = item.get("DataReuniaoCopom")
        rate = item.get("MetaSelic")
        if not number or not reference or rate is None:
            continue
        number = int(number)
        row: _RateRow = {
            "meeting_number": number,
            "reference_date": str(date.fromisoformat(reference[:10])),
            "selic": float(rate),
        }
        if number not in history or (
            row["reference_date"] > history[number]["reference_date"]
        ):
            history[number] = row
    if not history:
        raise ValueError("Histórico oficial da Selic vazio.")
    _archive_response(
        raw / "bcb" / "selic", Cfg.COPOM_RATE_HISTORY_URL, contents
    )
    try:
        publications = _minutes_dates(raw)
    except (OSError, requests.RequestException, ValueError) as error:
        logger.warning(
            "Falha ao atualizar as datas das atas do Copom: {}", error
        )
        current = history_path(processed)
        previous = read_history(current) if current else []
        publications = {
            (row["meeting_number"], row["reference_date"]): row[
                "publication_date"
            ]
            for row in previous
            if "publication_date" in row
        }
    for number, entry in history.items():
        if publication := publications.get((number, entry["reference_date"])):
            entry["publication_date"] = publication
    normalized = json.dumps([history[key] for key in sorted(history)]).encode()
    version = hashlib.sha256(normalized).hexdigest()
    _publish_file(interim / "bcb" / "selic" / f"{version}.json", normalized)
    _publish_file(processed / f"{version}.json", normalized)
    _publish_file(processed / "CURRENT", (version + "\n").encode("ascii"))
    return len(history)
