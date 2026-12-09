"""Publish annual Focus expectations from the Banco Central do Brasil."""

import hashlib
import json
import math
import os
import re
from datetime import UTC, date, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict
from urllib.parse import quote, urlencode

import pandas as pd
import requests
from filelock import FileLock

from lastro_ai import config as Cfg

_ENDPOINT = (
    "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/"
    "ExpectativasMercadoAnuais"
)
_INDICATORS = ("IPCA", "Selic", "PIB Total", "Câmbio", "IGP-M")
_PAGE_SIZE = 5000


class _Observation(TypedDict):
    """One daily market median for an indicator and target year."""

    indicator: str
    observation: str
    target_year: int
    median: float


def _write_file(path: Path, contents: bytes) -> None:
    """Atomically publish bytes on the destination filesystem.

    Args:
        path: Destination file.
        contents: Complete file contents.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_bytes(contents)
        os.replace(pending, path)


def focus_path(root: Path) -> Path | None:
    """Resolve the immutable Focus dataset selected by CURRENT.

    Args:
        root: Processed dataset directory.

    Returns:
        Versioned Parquet file, if published.

    Raises:
        ValueError: The version pointer is invalid.
    """
    try:
        version = (root / "CURRENT").read_text("ascii").strip()
    except FileNotFoundError:
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", version):
        raise ValueError("Identificador inválido do histórico Focus.")
    return root / f"{version}.parquet"


def read_focus(path: Path) -> pd.DataFrame:
    """Verify and read a published Focus version.

    Args:
        path: Content-addressed Parquet file.

    Returns:
        Daily market medians by indicator and target year.

    Raises:
        ValueError: The bytes do not match the version identifier.
    """
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != path.stem:
        raise ValueError("Falha de integridade no histórico Focus.")
    return pd.read_parquet(BytesIO(contents))


def _focus_snapshot(data: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Find the latest observation for each series before an exclusive cutoff.

    Args:
        data: Published annual medians with typed observation dates.
        cutoff: Date excluded from the snapshot.

    Returns:
        Latest observations from the 14 days before the cutoff.
    """
    recent = data[
        data["observation"].between(
            cutoff - pd.Timedelta(days=14), cutoff, inclusive="left"
        )
    ]
    return recent.sort_values("observation").drop_duplicates(
        ["indicator", "target_year"], keep="last"
    )


def compare_focus(data: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Pair each pre-decision median with its reading four weeks earlier.

    Args:
        data: Published annual medians with typed observation dates.
        cutoff: Decision date, excluded from the current snapshot.

    Returns:
        Current observations, comparable collection dates and revisions.
    """
    if data.empty:
        return data
    current = _focus_snapshot(data, cutoff)
    previous = _focus_snapshot(data, cutoff - pd.Timedelta(weeks=4))
    paired = current.merge(
        previous,
        how="left",
        on=["indicator", "target_year"],
        suffixes=("", "_previous"),
    )
    paired["revision"] = paired["median"] - paired["median_previous"]
    return paired


def _fetch_year(year: int, raw: Path) -> list[_Observation]:
    """Archive official responses and normalize one observation year.

    Args:
        year: Calendar year in which the expectations were collected.
        raw: Immutable archive for Focus observations.

    Returns:
        Normalized daily medians for the selected indicators.

    Raises:
        ValueError: The provider returned invalid or conflicting observations.
    """
    indicators = " or ".join(f"Indicador eq '{name}'" for name in _INDICATORS)
    params = {
        "$filter": (
            f"Data ge '{year}-01-01' and Data lt '{year + 1}-01-01' "
            f"and baseCalculo eq 0 and ({indicators})"
        ),
        "$select": "Indicador,Data,DataReferencia,Mediana",
        "$orderby": "Data,Indicador,DataReferencia",
        "$format": "json",
        "$top": str(_PAGE_SIZE),
    }
    rows: dict[tuple[str, str, int], _Observation] = {}
    pages_seen = set()
    offset = 0
    while True:
        params["$skip"] = str(offset)
        url = f"{_ENDPOINT}?{urlencode(params, quote_via=quote)}"
        with requests.get(url, timeout=Cfg.DOWNLOAD_TIMEOUT) as response:
            response.raise_for_status()
            contents = response.content
        digest = hashlib.sha256(contents).hexdigest()
        if digest in pages_seen:
            raise ValueError("A paginação das séries Focus deixou de avançar.")
        pages_seen.add(digest)
        archive = raw / str(year) / digest
        receipt = archive / "source.json"
        archive.mkdir(parents=True, exist_ok=True)
        with FileLock(archive / ".archive.lock"):
            if not (archive / "response.json").exists():
                _write_file(archive / "response.json", contents)
            if not receipt.exists():
                metadata = {
                    "url": url,
                    "sha256": digest,
                    "collected_at": datetime.now(UTC).isoformat(),
                }
                _write_file(receipt, json.dumps(metadata).encode("utf-8"))
        payload = json.loads(contents)
        items = payload.get("value") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise ValueError(f"Resposta inesperada do Focus para {year}.")
        if not items:
            break
        for item in items:
            if item["Mediana"] is None:
                continue
            indicator = item["Indicador"]
            observation = date.fromisoformat(item["Data"])
            target_year = int(item["DataReferencia"])
            median = float(item["Mediana"])
            if (
                observation.year != year
                or indicator not in _INDICATORS
                or not math.isfinite(median)
            ):
                raise ValueError(f"Observação Focus inválida para {year}.")
            key = indicator, observation.isoformat(), target_year
            if key in rows and rows[key]["median"] != median:
                raise ValueError("Medianas divergentes na mesma série Focus.")
            rows[key] = {
                "indicator": indicator,
                "observation": observation.isoformat(),
                "target_year": target_year,
                "median": median,
            }
        if len(items) < _PAGE_SIZE and not payload.get("@odata.nextLink"):
            break
        offset += len(items)
    return [rows[key] for key in sorted(rows)]


def refresh_focus(
    raw: Path, interim: Path, processed: Path, start_year: int, end_year: int
) -> int:
    """Publish the requested coverage as one verified Focus version.

    Args:
        raw: Raw data root.
        interim: Staging data root.
        processed: Processed Focus directory.
        start_year: First observation year to collect.
        end_year: Last observation year to collect.

    Returns:
        Number of published observations.

    Raises:
        ValueError: The interval is invalid or an observation year is empty.
    """
    if not 1900 <= start_year <= end_year <= date.today().year:
        raise ValueError("Intervalo de coleta Focus inválido.")
    processed.mkdir(parents=True, exist_ok=True)
    archive = raw / "bcb" / "focus"
    records = []
    with FileLock(processed / ".refresh.lock"):
        for year in range(start_year, end_year + 1):
            rows = _fetch_year(year, archive)
            if not rows:
                raise ValueError(f"Focus sem observações para {year}.")
            normalized = json.dumps(rows, ensure_ascii=False).encode("utf-8")
            digest = hashlib.sha256(normalized).hexdigest()
            stage = interim / "bcb" / "focus" / str(year) / f"{digest}.json"
            if not stage.exists():
                _write_file(stage, normalized)
            records.extend(rows)
        output = BytesIO()
        pd.DataFrame(records).to_parquet(output, index=False)
        contents = output.getvalue()
        version = hashlib.sha256(contents).hexdigest()
        path = processed / f"{version}.parquet"
        if not path.exists():
            _write_file(path, contents)
        _write_file(processed / "CURRENT", (version + "\n").encode("ascii"))
    return len(records)
