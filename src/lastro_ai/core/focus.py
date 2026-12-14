"""Publish and compare official Focus expectations around Copom decisions."""

import hashlib
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict
from urllib.parse import quote, urlencode
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from filelock import FileLock
from loguru import logger

from lastro_ai import config as Cfg

_ENDPOINT = (
    "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/"
)
_ANNUAL = "ExpectativasMercadoAnuais"
_MEETING = "ExpectativasMercadoSelic"
_INDICATORS = (
    "IPCA",
    "Selic",
    "PIB Total",
    "Câmbio",
    "IGP-M",
    "Resultado primário",
    "Resultado nominal",
    "Dívida líquida do setor público",
)
_PAGE_SIZE = 5000
_BULLETINS = f"{Cfg.BCB_BASE_URL}/api/servico/sitebcb/focus"
_BRASILIA = ZoneInfo("America/Sao_Paulo")


class _Observation(TypedDict):
    """One daily reading for an annual or meeting-specific target."""

    indicator: str
    observation: str
    target_year: int | None
    target_meeting: str | None
    median: float
    stddev: float | None
    respondents: int | None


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


def _archive_response(root: Path, url: str, contents: bytes) -> None:
    """Preserve the original response and its collection receipt.

    Args:
        root: Source and year partition in the raw archive.
        url: Official source URL used in the request.
        contents: Unmodified response body.
    """
    digest = hashlib.sha256(contents).hexdigest()
    archive = root / digest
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


def _bulletin_records(contents: bytes) -> list[dict]:
    """Decode the official website's Focus publication records.

    Args:
        contents: Raw response of the Focus publication archive.

    Returns:
        Records exposed by the official service.

    Raises:
        ValueError: The response has no list of publications.
    """
    payload = json.loads(contents)
    records = payload.get("conteudo") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError("Formato inesperado no arquivo de boletins Focus.")
    return records


def _bulletin_day(value: str) -> date:
    """Read a Focus archive timestamp in Brasília time.

    Args:
        value: Official publication or reference timestamp.

    Returns:
        Local calendar date, preserving date-only reference values.
    """
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.astimezone(_BRASILIA)
    return timestamp.date()


def _bulletin_publication(contents: bytes, reference: date) -> date:
    """Validate a bulletin identity and return its actual publication day.

    Args:
        contents: Original response for the bulletin.
        reference: Latest collection date reported for the edition.

    Returns:
        Publication day recorded by the official archive.

    Raises:
        ValueError: The service returned a different edition or invalid dates.
    """
    records = _bulletin_records(contents)
    if len(records) == 1:
        record = records[0]
        if _bulletin_day(record["DataReferencia"]) == reference:
            publication = _bulletin_day(record["data"])
            if publication >= reference:
                return publication
    raise ValueError(
        f"Publicação Focus sem data verificável para {reference}."
    )


def _fetch_bulletin(reference: date, raw: Path) -> tuple[date, date | None]:
    """Reuse verified bulletin metadata or request it from the BCB.

    Args:
        reference: Bulletin's collection date from the official index.
        raw: Root of the Focus raw archive.

    Returns:
        Collection and publication dates, or a gap for an unavailable edition.
    """
    root = raw / "boletins" / str(reference.year) / reference.isoformat()
    try:
        for cached in root.glob("*/response.json"):
            contents = cached.read_bytes()
            if hashlib.sha256(contents).hexdigest() == cached.parent.name:
                return reference, _bulletin_publication(contents, reference)
            logger.warning(
                "Falha de integridade no boletim Focus {}.", reference
            )
        query = urlencode(
            {"filtro": f"IdentificadorUrl eq '{reference:%d%m%Y}'"}
        )
        url = f"{_BULLETINS}/principal?{query}"
        with requests.get(url, timeout=Cfg.DOWNLOAD_TIMEOUT) as response:
            response.raise_for_status()
            contents = response.content
        publication = _bulletin_publication(contents, reference)
        _archive_response(root, url, contents)
        return reference, publication
    except (
        OSError,
        requests.RequestException,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        logger.warning(
            "Data de publicação do Focus indisponível para {}: {}",
            reference,
            error,
        )
        return reference, None


def _focus_publications(
    raw: Path, start_year: int, end_year: int
) -> dict[str, str]:
    """Map daily collections to the dates of the corresponding weekly batches.

    Args:
        raw: Root of the Focus raw archive.
        start_year: First collection year requested.
        end_year: Last collection year requested.

    Returns:
        Publication days keyed by covered ISO collection dates.

    """
    references: set[date] = set()
    for year in range(start_year, end_year + 1):
        start = date(year, 1, 1)
        end = date(year + 1, 1, 8 if year == end_year else 1)
        query = urlencode(
            {
                "quantidade": 1000,
                "filtro": (
                    f"DataReferencia ge datetime'{start}T00:00:00Z' and "
                    f"DataReferencia lt datetime'{end}T00:00:00Z'"
                ),
            }
        )
        url = f"{_BULLETINS}/ultimas?{query}"
        with requests.get(url, timeout=Cfg.DOWNLOAD_TIMEOUT) as response:
            response.raise_for_status()
            contents = response.content
        references.update(
            reference
            for item in _bulletin_records(contents)
            if start
            <= (reference := _bulletin_day(item["DataReferencia"]))
            < end
        )
        _archive_response(
            raw / "boletins" / "catalogo" / str(year), url, contents
        )
    availability: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for reference, publication in pool.map(
            partial(_fetch_bulletin, raw=raw), sorted(references)
        ):
            if publication is None:
                continue
            for days_before in range(reference.weekday() + 1):
                observation = (
                    reference - timedelta(days=days_before)
                ).isoformat()
                day = publication.isoformat()
                availability[observation] = min(
                    availability.get(observation, day), day
                )
    if not availability:
        logger.warning("Focus sem datas de publicação verificadas no período.")
    return availability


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
        Daily market medians by indicator and annual or meeting target.

    Raises:
        ValueError: The bytes do not match the version identifier.
    """
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != path.stem:
        raise ValueError("Falha de integridade no histórico Focus.")
    return pd.read_parquet(BytesIO(contents))


def _focus_snapshot(
    data: pd.DataFrame, cutoff: pd.Timestamp, date_field: str
) -> pd.DataFrame:
    """Find the latest observation for each series before an exclusive cutoff.

    Args:
        data: Published annual medians with typed observation dates.
        cutoff: Date excluded from the snapshot.
        date_field: Official publication date or legacy collection date.

    Returns:
        Latest observations from the 14 days before the cutoff.
    """
    recent = data[
        data[date_field].between(
            cutoff - pd.Timedelta(days=14), cutoff, inclusive="left"
        )
    ]
    return recent.sort_values([date_field, "observation"]).drop_duplicates(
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
    date_field = "published_on" if "published_on" in data else "observation"
    fields = list(
        dict.fromkeys(
            ["indicator", "observation", "target_year", "median", date_field]
        )
    )
    data = data.loc[
        data["target_year"].notna(),
        fields,
    ]
    current = _focus_snapshot(data, cutoff, date_field)
    previous = _focus_snapshot(
        data, cutoff - pd.Timedelta(weeks=4), date_field
    )
    paired = current.merge(
        previous,
        how="left",
        on=["indicator", "target_year"],
        suffixes=("", "_previous"),
    )
    paired["revision"] = paired["median"] - paired["median_previous"]
    return paired


def meeting_focus_codes(
    data: pd.DataFrame, cutoff: pd.Timestamp, scheduled: tuple[str, ...] = ()
) -> tuple[str | None, str | None]:
    """Identify the Selic survey series that closes on the decision date.

    Args:
        data: Published Focus medians with typed observation dates.
        cutoff: Copom decision date.
        scheduled: Official ordinary decision dates in the selected year.

    Returns:
        The uniquely matched meeting code and the following annual slot.
    """
    if data.empty or "target_meeting" not in data:
        return None, None
    final = data.groupby("target_meeting")["observation"].max()
    if final.empty:
        return None, None
    matches = final[
        final.eq(cutoff) & final.index.str.endswith(f"/{cutoff.year}")
    ]
    day = cutoff.date().isoformat()
    days = sorted(set(scheduled))
    if len(matches) == 1 and final.max() > cutoff:
        code = str(matches.index[0])
        slot = int(code.split("/")[0][1:])
    elif len(days) == 8 and day in days:
        slot = days.index(day) + 1
        code = f"R{slot}/{cutoff.year}"
    else:
        return None, None
    following = (
        f"R{slot + 1}/{cutoff.year}" if slot < 8 else f"R1/{cutoff.year + 1}"
    )
    return (
        code if code in final.index else None,
        following if following in final.index else None,
    )


def meeting_focus_readings(
    data: pd.DataFrame,
    cutoff: pd.Timestamp,
    codes: tuple[str | None, str | None],
) -> pd.DataFrame:
    """Select the most recent public pre-decision reading for each target.

    Args:
        data: Daily Focus data filtered by the selected publication day.
        cutoff: Decision date, excluded from the pre-decision readings.
        codes: Focus targets for the selected and following meetings.

    Returns:
        One row per available target, with the original dates and statistics.
    """
    available = [code for code in codes if code is not None]
    if data.empty or not available or "target_meeting" not in data:
        return data.iloc[:0]
    dated = "published_on" in data
    day = "published_on" if dated else "observation"
    mask = data[day].lt(cutoff) & data["target_meeting"].isin(available)
    if not dated:
        mask &= data[day].ge(cutoff - pd.Timedelta(days=6))
    order = [day, "observation"] if dated else [day]
    targets = {code: index for index, code in enumerate(available)}
    return (
        data.loc[mask]
        .sort_values(order, ascending=False)
        .drop_duplicates("target_meeting")
        .sort_values("target_meeting", key=lambda values: values.map(targets))
    )


def focus_windows(
    data: pd.DataFrame,
    cutoff: pd.Timestamp,
    meeting_codes: tuple[str | None, str | None],
) -> pd.DataFrame:
    """Select a collection per series in five disjoint decision windows.

    Args:
        data: Published Focus medians with typed observation dates.
        cutoff: Copom decision date, excluded from all five windows.
        meeting_codes: Survey codes for the selected and following meetings.

    Returns:
        Dated snapshots with revisions against the last pre-decision window.
    """
    if data.empty:
        return data
    date_field = "published_on" if "published_on" in data else "observation"
    start = cutoff - pd.Timedelta(days=20)
    end = cutoff + pd.Timedelta(days=14)
    recent = data.loc[data[date_field].between(start, end)].copy()
    if "target_meeting" not in recent:
        recent["target_meeting"] = pd.Series(
            index=recent.index, dtype="string"
        )
    recent = recent[
        recent["target_year"].between(cutoff.year, cutoff.year + 3)
        | recent["target_meeting"].isin(
            [code for code in meeting_codes if code is not None]
        )
    ].sort_values([date_field, "observation"])
    keys = ["indicator", "target_year", "target_meeting"]
    day = (recent[date_field] - cutoff).dt.days
    snapshots = pd.concat(
        [
            recent[day.between(first, last)]
            .drop_duplicates(keys, keep="last")
            .assign(window=last)
            for first, last in (
                (-20, -14),
                (-13, -7),
                (-6, -1),
                (1, 7),
                (8, 14),
            )
        ],
        ignore_index=True,
    )
    baseline = snapshots.loc[
        snapshots["window"] == -1, [*keys, "median"]
    ].rename(columns={"median": "baseline"})
    snapshots = snapshots.merge(baseline, on=keys, how="left")
    snapshots["revision"] = (
        snapshots["median"] - snapshots["baseline"]
    ).round(4)
    return snapshots


def _fetch_year(year: int, raw: Path, endpoint: str) -> list[_Observation]:
    """Archive and normalize one official Focus resource and collection year.

    Args:
        year: Calendar year in which the expectations were collected.
        raw: Immutable archive for Focus observations.
        endpoint: Official annual or meeting-specific resource name.

    Returns:
        Normalized daily medians for the selected indicators.

    Raises:
        ValueError: The provider returned invalid or conflicting observations.
    """
    annual = endpoint == _ANNUAL
    reference_field = "DataReferencia" if annual else "Reuniao"
    indicators = _INDICATORS if annual else ("Selic",)
    filter_indicators = " or ".join(
        f"Indicador eq '{name}'" for name in indicators
    )
    params = {
        "$filter": (
            f"Data ge '{year}-01-01' and Data lt '{year + 1}-01-01' "
            f"and baseCalculo eq 0 and ({filter_indicators})"
        ),
        "$select": (
            f"Indicador,Data,{reference_field},Mediana"
            + ("" if annual else ",DesvioPadrao,numeroRespondentes")
        ),
        "$orderby": f"Data,Indicador,{reference_field}",
        "$format": "json",
        "$top": str(_PAGE_SIZE),
    }
    rows: dict[tuple[str, str, str], _Observation] = {}
    pages_seen = set()
    offset = 0
    while True:
        params["$skip"] = str(offset)
        url = f"{_ENDPOINT}{endpoint}?{urlencode(params, quote_via=quote)}"
        with requests.get(url, timeout=Cfg.DOWNLOAD_TIMEOUT) as response:
            response.raise_for_status()
            contents = response.content
        digest = hashlib.sha256(contents).hexdigest()
        if digest in pages_seen:
            raise ValueError("A paginação das séries Focus deixou de avançar.")
        pages_seen.add(digest)
        _archive_response(raw / endpoint / str(year), url, contents)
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
            reference = item[reference_field]
            median = float(item["Mediana"])
            if (
                observation.year != year
                or indicator not in indicators
                or not math.isfinite(median)
                or (
                    not annual and not re.fullmatch(r"R[1-8]/\d{4}", reference)
                )
            ):
                raise ValueError(f"Observação Focus inválida para {year}.")
            deviation = item.get("DesvioPadrao")
            stddev = float(deviation) if deviation is not None else None
            respondents = item.get("numeroRespondentes")
            if (
                stddev is not None
                and (not math.isfinite(stddev) or stddev < 0)
            ) or (
                respondents is not None
                and (type(respondents) is not int or respondents < 0)
            ):
                raise ValueError("Dispersão ou contagem inválida no Focus.")
            key = indicator, observation.isoformat(), reference
            row: _Observation = {
                "indicator": indicator,
                "observation": observation.isoformat(),
                "target_year": int(reference) if annual else None,
                "target_meeting": None if annual else reference,
                "median": median,
                "stddev": stddev,
                "respondents": respondents,
            }
            if key in rows and rows[key] != row:
                raise ValueError(
                    "Estatísticas divergentes na mesma série Focus."
                )
            rows[key] = row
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
            annual = _fetch_year(year, archive, _ANNUAL)
            if not annual:
                raise ValueError(f"Focus sem observações para {year}.")
            meetings = _fetch_year(year, archive, _MEETING)
            for endpoint, rows in ((_ANNUAL, annual), (_MEETING, meetings)):
                normalized = json.dumps(rows, ensure_ascii=False).encode(
                    "utf-8"
                )
                digest = hashlib.sha256(normalized).hexdigest()
                stage = (
                    interim
                    / "bcb"
                    / "focus"
                    / endpoint
                    / str(year)
                    / f"{digest}.json"
                )
                if not stage.exists():
                    _write_file(stage, normalized)
                records.extend(rows)
        output = BytesIO()
        frame = pd.DataFrame(records).astype(
            {
                "target_year": "Int64",
                "target_meeting": "string",
                "stddev": "Float64",
                "respondents": "Int64",
            }
        )
        availability = _focus_publications(archive, start_year, end_year)
        frame["published_on"] = pd.to_datetime(
            frame["observation"].map(availability)
        )
        frame.to_parquet(output, index=False)
        contents = output.getvalue()
        version = hashlib.sha256(contents).hexdigest()
        path = processed / f"{version}.parquet"
        if not path.exists():
            _write_file(path, contents)
        _write_file(processed / "CURRENT", (version + "\n").encode("ascii"))
    return len(records)
