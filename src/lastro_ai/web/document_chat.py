"""On-demand document chat inside the Streamlit dashboard."""

from collections.abc import Callable
from dataclasses import dataclass, field

import streamlit as st
from groq import APIError
from httpx import HTTPError
from loguru import logger
from ollama import ResponseError

from lastro_ai.api.qa import Scope

_CONTEXT = "document_chat_context"
_CONVERSATIONS = "document_chat_conversations"
_INPUT = "document_chat_question"
_PROVIDER = "document_chat_provider"


@dataclass(frozen=True)
class ChatContext:
    """Dashboard context attached to an open chat dialog."""

    meeting: int | None = None
    corpus_version: str | None = None


@dataclass
class Conversation:
    """Transcript and resolved scope within one browser session."""

    scope: Scope = Scope()
    turns: list[tuple[str, str]] = field(default_factory=list)


def open_chat(
    meeting: int | None = None,
    corpus_version: str | None = None,
    suggestion: str | None = None,
) -> None:
    """Open the chat and optionally prefill an editable question.

    Args:
        meeting: Selected Copom meeting for a contextual conversation.
        corpus_version: Corpus generation displayed with that meeting.
        suggestion: Draft question to show before the user submits it.
    """
    st.session_state[_CONTEXT] = ChatContext(meeting, corpus_version)
    st.session_state[_INPUT] = suggestion or ""


def _close_chat() -> None:
    """Dismiss the dialog while retaining browser-session conversations."""
    st.session_state.pop(_CONTEXT, None)


def _clear_conversation(meeting: int | None) -> None:
    """Start a fresh transcript within the current dashboard context.

    Args:
        meeting: Conversation key, with None for the full corpus.
    """
    st.session_state[_CONVERSATIONS].pop(meeting, None)
    st.session_state[_INPUT] = ""


@st.dialog("Consultar documentos", width="large", on_dismiss=_close_chat)
def _chat_dialog(
    ask: Callable[
        [str, str, Scope, int | None, str | None], tuple[str, Scope]
    ],
    context: ChatContext,
    providers: tuple[str, ...],
    default_provider: str,
) -> None:
    """Render the transcript and answer a submitted question.

    Args:
        ask: Answer a question and return its resolved document scope.
        context: Dashboard meeting and corpus version, if selected.
        providers: Providers configured for web use.
        default_provider: Provider preferred by the server configuration.
    """
    conversations = st.session_state.setdefault(_CONVERSATIONS, {})
    conversation = conversations.setdefault(context.meeting, Conversation())
    if context.meeting is None:
        st.caption("Consulte atas do Copom, RPM e RI publicados no acervo.")
    else:
        st.caption(
            f"Reunião de referência: {context.meeting}ª. "
            "Para mudar o recorte, indique o documento ou o período."
        )

    settings, actions = st.columns([1, 1], vertical_alignment="bottom")
    preferred = st.session_state.get(_PROVIDER, default_provider)
    if preferred not in providers:
        preferred = default_provider
    provider = settings.selectbox(
        "Provedor de IA",
        providers,
        index=providers.index(preferred),
        key="document_chat_provider_select",
    )
    st.session_state[_PROVIDER] = provider
    actions.button(
        "Nova conversa",
        on_click=_clear_conversation,
        args=(context.meeting,),
        disabled=not conversation.turns,
    )

    transcript = st.container(
        height=340 if conversation.turns else "content",
        key="document_chat_transcript",
    )
    submitted = st.chat_input("Digite sua pergunta", key=_INPUT)
    with transcript:
        for prompt, answer in conversation.turns:
            with st.chat_message("user"):
                st.text(prompt)
            with st.chat_message("assistant"):
                st.markdown(answer)
        if not submitted or not (question := submitted.strip()):
            return
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Consultando as fontes…"):
                    answer, scope = ask(
                        question,
                        provider,
                        conversation.scope,
                        context.meeting,
                        context.corpus_version,
                    )
            except (
                APIError,
                HTTPError,
                ResponseError,
                ConnectionError,
            ) as error:
                logger.warning("Falha do provedor: {}", type(error).__name__)
                st.warning("O provedor está indisponível. Tente novamente.")
            except (OSError, KeyError, ValueError, RuntimeError) as error:
                logger.warning("Falha na consulta: {}", type(error).__name__)
                st.warning("Verifique o acervo local e a configuração da IA.")
            else:
                conversation.scope = scope
                conversation.turns.append((question, answer))
                st.markdown(answer)


def render_chat(
    ask: Callable[
        [str, str, Scope, int | None, str | None], tuple[str, Scope]
    ],
    providers: tuple[str, ...],
    default_provider: str,
) -> None:
    """Display the chat only after a user opens it.

    Args:
        ask: Answer a question with the existing citation pipeline.
        providers: Providers configured for web use.
        default_provider: Provider preferred by the server configuration.
    """
    context = st.session_state.get(_CONTEXT)
    if context is not None:
        preferred = (
            default_provider if default_provider in providers else providers[0]
        )
        _chat_dialog(ask, context, providers, preferred)
