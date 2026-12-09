"""Conversational orchestration and citation validation."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock

from loguru import logger

from lastro_ai.api.qa import Evidence, Retrieval, Scope


@dataclass(frozen=True)
class Answer:
    """Renderable answer with backend-resolved citations."""

    status: str
    text: str
    sources: tuple[Evidence, ...] = ()
    citation_groups: tuple[tuple[Evidence, ...], ...] = ()

    def markdown(self) -> str:
        """Render the validated response and links to official sources.

        Returns:
            Markdown for chat and terminal output.
        """
        links = []
        for source in self.sources:
            label = source.document_id
            url = source.url
            if source.page is not None:
                label = f"{label}, página {source.page}"
                url = f"{url}#page={source.page}"
            links.append(f"- [{source.identifier} · {label}]({url})")
        return self.text + (
            "\n\n**Fontes**\n\n" + "\n".join(links) if links else ""
        )


class LastroAgent:
    """Answer one conversational turn using cited corpus evidence."""

    def __init__(
        self,
        retrieve: Callable[[str, Scope], Retrieval],
        generate: Callable[[list[tuple[str, str]]], str],
        prompt: str,
        scope: Scope = Scope(),
    ) -> None:
        """Connect retrieval, generation and conversational scope.

        Args:
            retrieve: Resolve candidates for a user turn.
            generate: Invoke the selected text model.
            prompt: System prompt.
            scope: Initial conversational scope.
        """
        self.retrieve = retrieve
        self.generate = generate
        self.prompt = prompt
        self.scope = scope
        self._lock = RLock()

    def answer(self, question: str, verbose: bool = False) -> Answer:
        """Answer a turn or report the missing coverage.

        Args:
            question: Current user message.
            verbose: Report retrieval counts in local logs.

        Returns:
            Validated status, answer and citations.
        """
        question = question.strip()
        if not question:
            return Answer("invalid_question", "Digite uma pergunta.")
        with self._lock:
            result = self.retrieve(question, self.scope)
            self.scope = result.scope
            if verbose:
                logger.info("Trechos recuperados: {}", len(result.evidence))
            if result.missing or not result.evidence:
                gap = ", ".join(result.missing)
                detail = f" Recorte indisponível: {gap}." if gap else ""
                coverage = (
                    f" Referência mais recente no recorte: "
                    f"{result.covered_through}."
                    if result.covered_through
                    else ""
                )
                return Answer(
                    "no_evidence",
                    f"Não encontrei evidência no acervo.{detail}{coverage}",
                )
            payload = {
                "question": question,
                "scope": {
                    "editions": result.scope.periods,
                    "meetings": result.scope.meetings,
                },
                "evidence": [
                    {
                        "id": item.identifier,
                        "edition": item.document_id,
                        "date": item.reference_date,
                        "text": item.text,
                    }
                    for item in result.evidence
                ],
            }
            messages = [
                ("system", self.prompt),
                ("human", json.dumps(payload, ensure_ascii=False)),
            ]
            answer = _validated_answer(
                self.generate(messages), result.evidence
            )
            if (
                answer.status == "ok"
                and result.latest_requested
                and result.covered_through
            ):
                return Answer(
                    answer.status,
                    f"{answer.text}\n\nCobertura do acervo até "
                    f"{result.covered_through}.",
                    answer.sources,
                    answer.citation_groups,
                )
            return answer

    def run(self, question: str, verbose: bool = False) -> str:
        """Return Markdown for existing command-line callers.

        Args:
            question: User question.
            verbose: Report retrieval metrics.

        Returns:
            Rendered answer.
        """
        return self.answer(question, verbose).markdown()


def _validated_answer(raw: str, sources: tuple[Evidence, ...]) -> Answer:
    """Accept only claims with references to retrieved evidence IDs.

    Args:
        raw: Model JSON output.
        sources: Candidate evidence authorized by the retriever.

    Returns:
        A validated answer or a bounded unsupported response.
    """
    unsupported = Answer(
        "unsupported", "Não consegui fundamentar a resposta nas fontes."
    )
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as error:
        logger.warning(
            "Resposta estruturada inválida: {}", type(error).__name__
        )
        return unsupported
    claims = payload.get("claims") if isinstance(payload, dict) else None
    if not isinstance(claims, list) or not claims:
        return unsupported
    available = {item.identifier: item for item in sources}
    lines = []
    used = {}
    groups = []
    for claim in claims:
        if not isinstance(claim, dict):
            return unsupported
        text = claim.get("text")
        identifiers = claim.get("evidence")
        if (
            not isinstance(text, str)
            or not text.strip()
            or "<think" in text.casefold()
            or re.search(r"https?://|\[E\d|<a\s", text, flags=re.I)
            or not isinstance(identifiers, list)
            or not identifiers
            or any(
                not isinstance(key, str) or key not in available
                for key in identifiers
            )
        ):
            return unsupported
        labels = tuple(dict.fromkeys(identifiers))
        used.update({key: available[key] for key in labels})
        groups.append(tuple(available[key] for key in labels))
        lines.append(f"{text.strip()} [{', '.join(labels)}]")
    return Answer(
        "ok", "\n\n".join(lines), tuple(used.values()), tuple(groups)
    )
