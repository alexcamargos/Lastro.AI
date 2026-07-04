#!/usr/bin/env python
# encoding: utf-8

# ------------------------------------------------------------------------------
#  Name: config.py
#  Version: 0.0.1
#
#  Summary: Lastro.AI: Seu Agente de Política Monetária.
#           Transforma relatórios estáticos do BACEN em conhecimento
#           dinâmico e preciso.
#
#  Author: Alexsander Lopes Camargos
#  Author-email: alexcamargos@gmail.com
#
#  License: MIT
# ------------------------------------------------------------------------------

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Base do projeto (cwd)
BASE_DIR: Path = Path(__file__).resolve().parent.parent


# Diretórios de Dados
DATA_DIR: Path = BASE_DIR / 'data'
RAW_DATA_DIR: Path = DATA_DIR / 'raw'
VECTOR_STORE_DIR: Path = DATA_DIR / 'vector_store'
ANALYTICS_DIR: Path = DATA_DIR / 'analytics'

# Endereços dos relatórios do BACEN
BCB_BASE_URL: str = 'https://www.bcb.gov.br'
BASE_REPORT_URL: str = 'https://www.bcb.gov.br/content/ri/relatorioinflacao/'
# Relatório de Inflação (RI) - formato até 2024.
RI_TEMPLATE: str = '{year}{month}/ri{year}{month}p.pdf'
# Relatório de Política Monetária (RPM) - novo formato após 2024.
RPM_TEMPLATE: str = '{year}{month}/rpm{year}{month}p.pdf'
REPORT_QUARTERS: list[str] = ['03', '06', '09', '12']

# Atas do Copom - API pública do Banco Central
COPOM_MINUTES_LIST_URL: str = (
    'https://www.bcb.gov.br/api/servico/sitebcb/atascopom/ultimas'
)
COPOM_MINUTES_DEFAULT_START_YEAR: int = 2020
COPOM_MINUTES_FETCH_LIMIT: int = 1000


# Configurações de IA: Modelo de Embeddings com suporte a Português.
EMBEDDING_MODEL_NAME: str = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
# Modelo de Re-Ranking (Cross-Encoder) para refinar a busca.
RERANKER_MODEL_NAME: str = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
INITIAL_RETRIEVAL_K: int = 20


# Configurações de Chunking
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 250
BATCH_SIZE: int = 25


# Configurações de Download
DOWNLOAD_TIMEOUT: tuple[int, int] = (15, 60)
DOWNLOAD_CHUNK_SIZE: int = 8192


# Vector Store filenames
VECTOR_STORE_INDEX_NAME: str = 'index.faiss'
VECTOR_STORE_DOCS_NAME: str = 'documents.pkl'
VECTOR_STORE_DOCS_JSONL_NAME: str = 'documents.jsonl'
VECTOR_STORE_MANIFEST_NAME: str = 'manifest.json'


# Diretório dos Prompts (Agora centralizado)
PROMPTS_DIR = BASE_DIR / 'lastro_ai' / 'prompts'
# Perfil de Prompt Ativo: 'slm' (instruções rígidas) ou 'std' (padrão)
PROMPT_PROFILE: str = os.getenv('PROMPT_PROFILE', 'slm')


# Configuração do Provedor de LLM Ativo:
# Exemplos: 'ollama', 'groq, 'openai', etc.
LLM_PROVIDER: str = os.getenv('LLM_PROVIDER', 'groq')


# Configurações de SLM (Ollama)
OLLAMA_BASE_URL: str = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
OLLAMA_MODEL_NAME: str = os.getenv('OLLAMA_MODEL_NAME', 'deepseek-r1:8b')


# Configurações de Groq
GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
GROQ_MODEL_NAME: str = os.getenv('GROQ_MODEL_NAME', 'qwen/qwen3-32b')


# Caminho para a aplicação Web (Chainlit)
WEB_APP_PATH: Path = BASE_DIR / 'lastro_ai' / 'web' / 'app.py'
STREAMLIT_APP_PATH: Path = BASE_DIR / 'lastro_ai' / 'web' / 'streamlit_app.py'
