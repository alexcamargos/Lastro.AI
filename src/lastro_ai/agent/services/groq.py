"""Groq language model adapter."""

from langchain_groq import ChatGroq

from lastro_ai import config as Cfg
from lastro_ai.api.qa import ANSWER_SCHEMA


def create_groq_model(model_name: str | None) -> ChatGroq:
    """Configure the Groq model for bounded JSON responses.

    Args:
        model_name: Optional model override.

    Returns:
        Groq client for structured text generation.
    """
    model = model_name or Cfg.GROQ_MODEL_NAME
    strict = model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
    response_format = {"type": "json_object"}
    if strict:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "lastro_answer",
                "strict": True,
                "schema": ANSWER_SCHEMA,
            },
        }
    return ChatGroq(
        model=model,
        temperature=0,
        max_tokens=4096,
        reasoning_effort="low" if strict else None,
        timeout=45,
        max_retries=1,
        api_key=Cfg.GROQ_API_KEY,
        model_kwargs={"response_format": response_format},
    )
