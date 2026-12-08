"""Chainlit entry point for the conversational agent."""

import chainlit as cl
from groq import APIError
from httpx import HTTPError
from loguru import logger
from ollama import ResponseError

from lastro_ai import bootstrap
from lastro_ai import config as Cfg
from lastro_ai.api.qa import Scope

bootstrap.validate_prompt()


@cl.on_chat_start
async def on_chat_start() -> None:
    """Select a provider and start a separate conversational scope."""
    providers = ["groq", "ollama"] if Cfg.GROQ_API_KEY else ["ollama"]
    default = (
        Cfg.LLM_PROVIDER if Cfg.LLM_PROVIDER in providers else providers[0]
    )
    inputs: list[cl.input_widget.InputWidget] = [
        cl.input_widget.Select(
            id="provider",
            label="Provedor de IA",
            values=providers,
            initial_index=providers.index(default),
        )
    ]
    settings = await cl.ChatSettings(inputs).send()
    await setup_agent(settings)
    await cl.Message(
        content="Pergunte sobre um RPM, RI ou uma ata do Copom."
    ).send()


@cl.on_settings_update
async def setup_agent(settings: dict) -> None:
    """Switch providers while preserving the current document scope.

    Args:
        settings: Provider preferences selected in the chat.
    """
    previous = cl.user_session.get("agent")
    scope = previous.scope if previous is not None else Scope()
    try:
        agent = bootstrap.create_agent(settings["provider"], scope)
    except ValueError as error:
        await cl.Message(content=str(error)).send()
    else:
        cl.user_session.set("agent", agent)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Run retrieval and show citations from validated sources.

    Args:
        message: User question in the chat session.
    """
    agent = cl.user_session.get("agent")
    if agent is None:
        await cl.Message(content="Selecione um provedor disponível.").send()
        return
    try:
        response = await cl.make_async(agent.answer)(message.content)
    except (APIError, HTTPError, ResponseError, ConnectionError) as error:
        logger.warning("Falha do provedor: {}", type(error).__name__)
        text = "O provedor está indisponível. Tente novamente."
    except (OSError, ValueError, RuntimeError) as error:
        logger.warning("Falha consultando o acervo: {}", type(error).__name__)
        text = "O acervo está indisponível. Verifique a publicação local."
    else:
        text = response.markdown()
    await cl.Message(content=text).send()
