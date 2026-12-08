"""Deterministic checks of corpus content and scoped retrieval."""

import json
import tomllib
from collections import Counter
from collections.abc import Callable
from importlib.resources import files

from lastro_ai.api.qa import Retrieval


def evaluate_retrieval(
    retrieve: Callable[[str], Retrieval],
    num_samples: int,
) -> None:
    """Evaluate expected editions with a fixed set of official questions.

    Args:
        retrieve: Production retrieval adapter.
        num_samples: Maximum number of golden cases to run.

    Raises:
        ValueError: The sample count is invalid.
        RuntimeError: At least one supported case failed.
    """
    if num_samples < 1:
        raise ValueError("O número de casos deve ser positivo.")
    fixture = files("lastro_ai").joinpath("prompts", "evaluation.toml")
    cases = tomllib.loads(fixture.read_text("utf-8"))["cases"][:num_samples]
    failures = 0
    for case in cases:
        result = retrieve(case["question"])
        expected = set(case["evidence"])
        retrieved = {item.document_id for item in result.evidence}
        passed = not result.missing and retrieved == expected
        failures += not passed
        print(
            json.dumps(
                {
                    "pergunta": case["question"],
                    "esperado": sorted(expected),
                    "encontrado": sorted(retrieved),
                    "lacunas": result.missing,
                    "confere": passed,
                },
                ensure_ascii=False,
            )
        )
    if failures:
        raise RuntimeError(f"{failures} de {len(cases)} recortes divergentes.")


def evaluate_pages(pages: list, num_files: int) -> None:
    """Report page and content counts for published editions.

    Args:
        pages: Normalized published pages.
        num_files: Maximum number of editions to inspect.
    """
    counts: Counter[str] = Counter()
    empty: Counter[str] = Counter()
    first_editions = sorted({page.metadata["document_id"] for page in pages})[
        : max(num_files, 0)
    ]
    for page in pages:
        identity = page.metadata["document_id"]
        if identity in first_editions:
            counts[identity] += 1
            empty[identity] += not bool(
                page.page_content or page.metadata.get("tables")
            )
    for identity in first_editions:
        print(
            f"{identity} | páginas {counts[identity]} "
            f"| vazias {empty[identity]}"
        )
