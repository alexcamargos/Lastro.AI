"""Ollama language model adapter."""

from langchain_ollama import ChatOllama

from lastro_ai import config as Cfg
from lastro_ai.api.qa import ANSWER_SCHEMA


def create_ollama_model(model_name: str | None) -> ChatOllama:
    """Configure a local Ollama model for bounded JSON responses.

    Args:
        model_name: Optional model override.

    Returns:
        Ollama client for structured text generation.
    """
    return ChatOllama(
        base_url=Cfg.OLLAMA_BASE_URL,
        model=model_name or Cfg.OLLAMA_MODEL_NAME,
        temperature=0,
        num_predict=1800,
        format=ANSWER_SCHEMA,
        keep_alive="5m",
        client_kwargs={"timeout": 60},
    )
