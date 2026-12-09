"""Load and validate packaged prompts."""

import tomllib
from functools import lru_cache
from importlib.resources import files
from typing import Any


@lru_cache(maxsize=1)
def _load_prompt_table() -> dict[str, Any]:
    """Read and parse the packaged prompt catalog.

    Returns:
        Parsed TOML mapping from ``agent.toml``.

    Raises:
        ValueError: The packaged TOML file cannot be read or parsed.
    """
    resource = files("lastro_ai").joinpath("prompts", "agent.toml")
    try:
        return tomllib.loads(resource.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ValueError("Falha ao carregar o catálogo de prompts.") from error


@lru_cache(maxsize=8)
def load_system_prompt(profile: str) -> str:
    """Load the response contract followed by the selected prompt profile.

    Args:
        profile: Prompt profile selected for the agent.

    Returns:
        Validated system instructions with the contract preceding style notes.

    Raises:
        ValueError: The packaged file or profile is invalid.
    """
    data = _load_prompt_table()
    try:
        contract = data["response"]["contract"]
        guidance = data["profiles"][profile]
    except KeyError as error:
        raise ValueError(
            f"Falha ao carregar o perfil de prompt {profile!r}."
        ) from error
    if not all(
        isinstance(item, str) and item.strip() for item in (contract, guidance)
    ):
        raise ValueError(f"Prompt vazio ou inválido no perfil {profile!r}.")
    return f"{contract.strip()}\n\n{guidance.strip()}"


def load_task_prompt(task: str, **params: object) -> str:
    """Load and format a packaged task prompt template.

    Args:
        task: Key inside the ``[tasks]`` section of ``agent.toml``.
        **params: Placeholder values used to format the template.

    Returns:
        Formatted task prompt text.

    Raises:
        ValueError: The task key is missing, empty, or fails formatting.
    """
    data = _load_prompt_table()
    try:
        template = data["tasks"][task]
    except KeyError as error:
        raise ValueError(
            f"Falha ao carregar o prompt da tarefa {task!r}."
        ) from error
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"Prompt vazio ou inválido na tarefa {task!r}.")
    text = template.strip()
    if not params:
        return text
    try:
        return text.format(**params)
    except (KeyError, ValueError) as error:
        raise ValueError(
            f"Falha ao formatar o prompt da tarefa {task!r}."
        ) from error
