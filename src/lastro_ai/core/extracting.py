"""Normalize PDF pages without removing lines by their vocabulary."""

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pdfplumber
from langchain_core.documents import Document

from lastro_ai.api.corpus import RawDocument

EXTRACTION_VERSION = 2
_COPOM_HEADER = re.compile(r"Banco Central do Brasil \d+ª Reunião do Copom")


def _page_body(page, tables: tuple) -> str:
    """Read page text independently of table cells and margin numbers.

    Args:
        page: Page opened by pdfplumber.
        tables: Bounding boxes of tables extracted separately.

    Returns:
        Page body in reading order.
    """

    def outside_table(char: dict) -> bool:
        """Check if a character lies outside all recognized tables.

        Args:
            char: Character geometry.

        Returns:
            Whether to keep the character in the body.
        """
        return not any(
            x0 <= char["x0"]
            and char["x1"] <= x1
            and top <= char["top"]
            and char["bottom"] <= bottom
            for x0, top, x1, bottom in tables
        )

    filtered = page.filter(outside_table)
    body = filtered.extract_text() or ""
    if page.page_number > 2 and _COPOM_HEADER.fullmatch(
        body.partition("\n")[0]
    ):
        # The early Copom template has two columns between a shared header
        # and footer. Read the left column before the right one.
        x0, y0, x1, y1 = filtered.bbox
        center = x0 + filtered.width * 0.515
        top = y0 + filtered.height * 0.09
        bottom = y0 + filtered.height * 0.92
        regions = (
            (x0, y0, x1, top),
            (x0, top, center, bottom),
            (center, top, x1, bottom),
            (x0, bottom, x1, y1),
        )
        body = "\n".join(
            part
            for bounds in regions
            if (part := filtered.crop(bounds).extract_text())
        )
    return body.replace("\ufffd", "").strip()


def _table_rows(table: list[list[str | None]]) -> str:
    """Preserve column labels and rows as independently searchable text.

    Args:
        table: Rows found by pdfplumber.

    Returns:
        Header and data rows separated by line breaks.
    """
    rows = []
    for row in table:
        if any(row):
            joined = [
                re.sub(r"\s+", " ", value or "").strip() for value in row
            ]
            rows.append("|" + "|".join(joined) + "|")
    return "\n".join(rows)


def extract_report_text(pdf_path: Path) -> list[Document]:
    """Read one PDF into physical numbered pages.

    Args:
        pdf_path: PDF to inspect.

    Returns:
        Extracted pages and separately extracted tables.
    """
    documents = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            tables = page.find_tables()
            known_tables = [
                item
                for table in tables
                if (item := _table_rows(table.extract()))
            ]
            documents.append(
                Document(
                    page_content=_page_body(
                        page,
                        tuple(table.bbox for table in tables),
                    ),
                    metadata={
                        "page": page.page_number,
                        "tables": known_tables,
                    },
                )
            )
    return documents


def normalize_document(raw: RawDocument, root: Path) -> list[Document]:
    """Validate and persist the normal form of an archived edition.

    Args:
        raw: Official raw PDF and receipt.
        root: Intermediate corpus directory.

    Returns:
        Normalized pages with complete source metadata.

    Raises:
        ValueError: The raw bytes disagree with the receipt or have no text.
    """
    if hashlib.sha256(raw.path.read_bytes()).hexdigest() != raw.sha256:
        raise ValueError(f"Falha de integridade no PDF {raw.source.url}.")
    source = raw.source
    folder = (
        root
        / "bcb"
        / source.document_type
        / source.reference_date[:4]
        / source.document_id
        / raw.sha256
    )
    folder.mkdir(parents=True, exist_ok=True)
    pages = extract_report_text(raw.path)
    if not any(page.page_content or page.metadata["tables"] for page in pages):
        raise ValueError(f"PDF sem texto extraível: {source.url}")
    metadata = {
        "extraction_version": EXTRACTION_VERSION,
        "source": source.url,
        "document_id": source.document_id,
        "document_type": source.document_type,
        "reference_date": source.reference_date,
        "publication_date": source.publication_date,
        "meeting_number": source.meeting_number,
        "sha256": raw.sha256,
        "collected_at": raw.collected_at,
    }
    for page in pages:
        page.metadata.update(metadata)
    with TemporaryDirectory(dir=folder) as temporary:
        pending = Path(temporary) / "pages.jsonl"
        with pending.open("w", encoding="utf-8") as stream:
            for page in pages:
                payload = {
                    "page_content": page.page_content,
                    "metadata": page.metadata,
                }
                stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        os.replace(pending, folder / f"pages-v{EXTRACTION_VERSION}.jsonl")
    return pages
