"""Terminal commands for ingestion, verification and local interfaces."""

import subprocess
import sys
from pathlib import Path
from threading import Event, Thread

import fire

from lastro_ai import bootstrap
from lastro_ai import config as Cfg
from lastro_ai.core.evaluator import evaluate_pages, evaluate_retrieval
from lastro_ai.core.extracting import extract_report_text
from lastro_ai.core.ingestion import (
    archive_document,
    known_sources,
    list_copom_minutes,
    report_sources,
    source_for_url,
)


class LastroCLI:
    """Expose the official corpus and conversational runtime."""

    def ingest(self, pdf_url: str) -> None:
        """Archive one official PDF and display its receipt path.

        Args:
            pdf_url: Canonical BCB PDF URL.
        """
        result = archive_document(source_for_url(pdf_url), Cfg.RAW_DATA_DIR)
        print(result.path)

    def extract(self, pdf_path: str) -> list[str]:
        """Inspect text from any local PDF without publishing it.

        Args:
            pdf_path: Local path for diagnostic extraction.

        Returns:
            Extracted text by physical page.
        """
        pages = extract_report_text(Path(pdf_path))
        return [
            "\n\n".join([page.page_content, *page.metadata["tables"]])
            for page in pages
        ]

    def process_report(
        self,
        pdf_url: str,
        chunk_size: int = Cfg.CHUNK_SIZE,
    ) -> None:
        """Archive, normalize and index one official edition.

        Args:
            pdf_url: Canonical BCB PDF URL.
            chunk_size: Maximum input tokens per indexed chunk.
        """
        bootstrap.ingestion_pipeline().process(
            [source_for_url(pdf_url)],
            chunk_size,
        )

    def vectorize(self, pdf_url: str) -> None:
        """Index a document by its official catalog URL.

        Args:
            pdf_url: Canonical BCB PDF URL.
        """
        self.process_report(pdf_url)

    def process_batch(self, years: int = 1) -> None:
        """Publish official quarterly reports for a rolling calendar period.

        Args:
            years: Number of years to look back.
        """
        bootstrap.ingestion_pipeline().process(
            report_sources(years),
            Cfg.CHUNK_SIZE,
            skip_unreleased=True,
        )

    def process_copom_minutes(
        self,
        start_year: int = Cfg.COPOM_MINUTES_DEFAULT_START_YEAR,
        end_year: int | None = None,
    ) -> None:
        """Index official minutes and update their independent rate history.

        Args:
            start_year: First year to include.
            end_year: Last year to include, defaulting to the current year.
        """
        sources = list_copom_minutes(start_year, end_year)
        bootstrap.ingestion_pipeline().process(sources, Cfg.CHUNK_SIZE)
        self.refresh_selic()

    def refresh_selic(self) -> None:
        """Publish the official history of target Selic decisions."""
        count = bootstrap.update_selic()
        print(
            f"Histórico oficial atualizado. Reuniões com meta Selic: {count}."
        )

    def refresh_copom(self) -> None:
        """Collect the official Copom agenda, communiqué and minutes.

        Raises:
            RuntimeError: One or more official sources could not be refreshed.
        """
        if not bootstrap.update_copom():
            raise RuntimeError(
                "A atualização das fontes do Copom foi parcial."
            )
        print("Calendário e publicações do Copom atualizados.")

    def refresh_focus(
        self,
        start_year: int = Cfg.COPOM_MINUTES_DEFAULT_START_YEAR,
        end_year: int | None = None,
    ) -> None:
        """Publish official annual projections and Selic medians by meeting.

        Args:
            start_year: First year of collection to include.
            end_year: Last year, defaulting to the current year.
        """
        count = bootstrap.update_focus(start_year, end_year)
        print(f"Histórico Focus atualizado. Observações publicadas: {count}.")

    def rebuild_database(self) -> None:
        """Rebuild the published corpus from known and archived editions."""
        sources = known_sources(Cfg.RAW_DATA_DIR)
        bootstrap.ingestion_pipeline(reuse_archived=True).process(
            sources,
            Cfg.CHUNK_SIZE,
            rebuild=True,
        )

    def inspect(self, limit: int = 3) -> None:
        """Inspect published chunks and their metadata.

        Args:
            limit: Maximum number of chunks to print.
        """
        for chunk in bootstrap.corpus().snapshot().documents[: max(0, limit)]:
            print(chunk.metadata)
            print(chunk.page_content)

    def search(self, question: str, k: int = 5) -> None:
        """Search the current processed corpus with official references.

        Args:
            question: Query for the retriever.
            k: Preferred number of evidence passages.
        """
        result = bootstrap.retriever().retrieve(question, k=k)
        if not result.evidence:
            print("Sem evidência no acervo para o recorte informado.")
        for item in result.evidence:
            print(f"{item.document_id} | {item.url}#page={item.page}")
            print(item.text)

    def ask(self, question: str, verbose: bool = False) -> None:
        """Print one validated answer or propagate an operational error.

        Args:
            question: User question.
            verbose: Include retrieval counts in the logs.
        """
        print(bootstrap.create_agent().run(question, verbose))

    def evaluate(self, num_files: int = 3) -> None:
        """Inspect published extraction coverage without remote inference.

        Args:
            num_files: Maximum number of editions to inspect.
        """
        evaluate_pages(bootstrap.corpus().snapshot().pages, num_files)

    def test_retrieval(self, num_samples: int = 5) -> None:
        """Check official evaluation queries against the published corpus.

        Args:
            num_samples: Maximum number of fixed evaluation cases.
        """
        evaluate_retrieval(bootstrap.retriever().retrieve, num_samples)

    def web(self, watch: bool = False, port: int = 8501) -> None:
        """Start the local dashboard and its document chat.

        Args:
            watch: Enable development reloads.
            port: Local HTTP port.
        """
        stop = Event()
        Thread(target=bootstrap.poll_copom, args=(stop,), daemon=True).start()
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    str(Cfg.STREAMLIT_APP_PATH),
                    "--server.headless=true",
                    "--server.address=127.0.0.1",
                    f"--server.port={port}",
                    f"--server.runOnSave={str(watch).lower()}",
                ],
                check=True,
            )
        finally:
            stop.set()

    def streamlit(self, port: int = 8501) -> None:
        """Start the integrated dashboard through the existing alias.

        Args:
            port: Local HTTP port.
        """
        self.web(port=port)


def main() -> None:
    """Run the installed CLI entry point."""
    fire.Fire(LastroCLI)
