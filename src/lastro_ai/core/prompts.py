"""Load and validate packaged prompts."""

import tomllib
from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=8)
def load_system_prompt(profile: str) -> str:
    """Load a known prompt profile and its response contract.

    Args:
        profile: Prompt profile selected for the agent.

    Returns:
        Validated system instructions.

    Raises:
        ValueError: The packaged file or profile is invalid.
    """
    resource = files("lastro_ai").joinpath("prompts", "agent.toml")
    try:
        data = tomllib.loads(resource.read_text(encoding="utf-8"))
        contract = data["response"]["contract"]
        guidance = data["profiles"][profile]
    except (OSError, KeyError, tomllib.TOMLDecodeError) as error:
        raise ValueError(
            f"Falha ao carregar o perfil de prompt {profile!r}."
        ) from error
    if not all(
        isinstance(item, str) and item.strip() for item in (contract, guidance)
    ):
        raise ValueError(f"Prompt vazio ou inválido no perfil {profile!r}.")
    return f"{guidance}\n\n{contract}"
