"""Document ingestion coordinated through injected adapters."""

from collections.abc import Callable
from datetime import date

from langchain_core.documents import Document
from loguru import logger
from requests import HTTPError

from lastro_ai.api.corpus import RawDocument, Source


class IngestionPipeline:
    """Acquire, normalize and publish official editions as a batch."""

    def __init__(
        self,
        acquire: Callable[[Source], RawDocument],
        normalize: Callable[[RawDocument], list[Document]],
        publish: Callable[[list[Document], bool, int], None],
    ) -> None:
        """Connect acquisition, normalization and publication.

        Args:
            acquire: Archive an official PDF.
            normalize: Extract and persist normalized pages.
            publish: Publish one generation after normalization.
        """
        self.acquire = acquire
        self.normalize = normalize
        self.publish = publish

    def process(
        self,
        sources: list[Source],
        size: int,
        *,
        rebuild: bool = False,
        skip_unreleased: bool = False,
    ) -> None:
        """Publish only after all required editions were processed.

        Args:
            sources: Official catalog records to process.
            size: Maximum input tokens per embedded chunk.
            rebuild: Replace the complete processed corpus.
            skip_unreleased: Permit a current-quarter report to be pending.
        """
        pages = []
        for source in sources:
            try:
                raw = self.acquire(source)
            except HTTPError as error:
                if (
                    skip_unreleased
                    and error.response is not None
                    and error.response.status_code == 404
                    and source.reference_date == date.today().strftime("%Y-%m")
                ):
                    logger.info(
                        "Publicação ainda indisponível: {}", source.url
                    )
                    continue
                raise
            pages.extend(self.normalize(raw))
        if pages:
            self.publish(pages, rebuild, size)
        else:
            logger.warning("Nenhuma edição nova para publicar.")
