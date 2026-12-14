"""Application settings shared by CLI and web entry points."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("LASTRO_DATA_DIR", str(Path.cwd() / "data")))
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
VECTOR_STORE_DIR = DATA_DIR / "processed" / "bcb" / "documents"
SELIC_HISTORY_DIR = DATA_DIR / "processed" / "bcb" / "selic"
FOCUS_HISTORY_DIR = DATA_DIR / "processed" / "bcb" / "focus"
COPOM_FEED_DIR = DATA_DIR / "processed" / "bcb" / "copom"
COPOM_REFRESH_SECONDS = 300

BCB_BASE_URL = "https://www.bcb.gov.br"
BASE_REPORT_URL = f"{BCB_BASE_URL}/content/ri/relatorioinflacao/"
COPOM_MINUTES_LIST_URL = (
    f"{BCB_BASE_URL}/api/servico/sitebcb/atascopom/ultimas"
)
COPOM_RATE_HISTORY_URL = (
    f"{BCB_BASE_URL}/api/servico/sitebcb/historicotaxasjuros"
)
COPOM_MINUTES_DATES_URL = (
    f"{BCB_BASE_URL}/api/servico/sitebcb/copom/atas?quantidade=1000"
)
FOCUS_CATALOG_URL = (
    "https://dadosabertos.bcb.gov.br/dataset/expectativas-mercado"
)
COPOM_MINUTES_DEFAULT_START_YEAR = 2020
COPOM_MINUTES_FETCH_LIMIT = 1000
DOWNLOAD_TIMEOUT = (15, 60)
DOWNLOAD_CHUNK_SIZE = 65536

EMBEDDING_MODEL_NAME = os.getenv(
    "LASTRO_EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
RERANKER_MODEL_NAME = os.getenv(
    "LASTRO_RERANKER_MODEL",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
)
INITIAL_RETRIEVAL_K = 20
CHUNK_SIZE = 128
CHUNK_OVERLAP = 24

PROMPT_PROFILE = os.getenv("PROMPT_PROFILE", "slm")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL_NAME = os.getenv("OLLAMA_MODEL_NAME", "deepseek-r1:8b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-20b")

STREAMLIT_APP_PATH = PACKAGE_DIR / "web" / "streamlit_app.py"
