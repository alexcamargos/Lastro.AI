#!/usr/bin/env python
# encoding: utf-8

# ------------------------------------------------------------------------------
#  Name: retrieval.py
#  Version: 0.1.0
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

from functools import lru_cache
from typing import TypedDict

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from lastro_ai import config as Cfg
from lastro_ai.core.embedding import VectorStore


LATEST_QUERY_TERMS = ('última', 'ultima', 'último', 'ultimo', 'mais recente')
COPOM_QUERY_TERMS = ('copom', 'ata', 'reunião', 'reuniao')
DECISION_TERMS = ('selic', 'juros', 'decidiu', 'decisão', 'decisao', 'reduzir', 'manter', 'elevar')
VECTOR_STORE_CACHE_FILES = (
    Cfg.VECTOR_STORE_INDEX_NAME,
    Cfg.VECTOR_STORE_DOCS_JSONL_NAME,
    Cfg.VECTOR_STORE_DOCS_NAME,
    Cfg.VECTOR_STORE_MANIFEST_NAME,
)
_VECTOR_STORE_CACHE: VectorStore | None = None
_VECTOR_STORE_SIGNATURE: tuple[tuple[str, int, int], ...] | None = None


class RetrievedChunk(TypedDict):
    """Resultado estruturado de recuperação para avaliação e formatação."""

    doc: Document
    score: float


def _vector_store_signature() -> tuple[tuple[str, int, int], ...]:
    """Assinatura dos arquivos persistidos usada para invalidar cache."""

    signature = []
    for filename in VECTOR_STORE_CACHE_FILES:
        path = Cfg.VECTOR_STORE_DIR / filename
        if path.exists():
            stat = path.stat()
            signature.append((filename, stat.st_mtime_ns, stat.st_size))

    return tuple(signature)


def _get_vector_store() -> VectorStore:
    """Recupera o VectorStore e recarrega se os arquivos em disco mudarem.

    Returns:
        VectorStore: Instância carregada do gerenciador de vetores.
    """

    global _VECTOR_STORE_CACHE, _VECTOR_STORE_SIGNATURE  # pylint: disable=global-statement

    current_signature = _vector_store_signature()
    if _VECTOR_STORE_CACHE is not None and current_signature == _VECTOR_STORE_SIGNATURE:
        return _VECTOR_STORE_CACHE

    vector_store = VectorStore(Cfg.EMBEDDING_MODEL_NAME)
    vector_store.load_vector_store(Cfg.VECTOR_STORE_DIR)

    _VECTOR_STORE_CACHE = vector_store
    _VECTOR_STORE_SIGNATURE = current_signature

    return vector_store


@lru_cache(maxsize=1)
def _get_reranker() -> CrossEncoder:
    """Recupera ou inicializa o modelo de Cross-Encoder para Re-Ranking (Lazy Loading).

    Returns:
        CrossEncoder: Instância do modelo carregado.
    """

    return CrossEncoder(Cfg.RERANKER_MODEL_NAME)


def _is_latest_copom_query(query: str) -> bool:
    """Detecta perguntas sobre a ata/reunião mais recente do Copom."""

    normalized_query = query.casefold()

    return (
        any(term in normalized_query for term in LATEST_QUERY_TERMS)
        and any(term in normalized_query for term in COPOM_QUERY_TERMS)
    )


def _latest_copom_decision_documents(vector_store: VectorStore) -> list[Document]:
    """Retorna chunks relevantes da ata mais recente do Copom."""

    copom_documents = [
        doc for doc in vector_store.documents
        if doc.metadata.get('document_type') == 'ata_copom' and doc.metadata.get('reference_date')
    ]

    if not copom_documents:
        return []

    latest_date = max(str(doc.metadata['reference_date']) for doc in copom_documents)
    latest_documents = [
        doc for doc in copom_documents
        if str(doc.metadata.get('reference_date')) == latest_date
    ]

    decision_documents = [
        doc for doc in latest_documents
        if any(term in (doc.page_content or '').casefold() for term in DECISION_TERMS)
    ]

    return decision_documents or latest_documents


def retrieve_chunks(query: str, k: int = 5) -> list[RetrievedChunk]:
    """Realiza busca semântica com re-ranking e retorna chunks estruturados.

    Processo:
        1. Recuperação (Retrieval): Busca K candidatos iniciais (broad recall) no banco vetorial.
        2. Re-ordenação (Re-Ranking): Usa um Cross-Encoder para pontuar a relevância de cada par (Query, Doc).
        3. Seleção: Retorna os top K documentos com maior pontuação.

    Args:
        query (str): A pergunta ou termo de pesquisa.
        k (int, optional): Número de trechos finais a recuperar. Padrão é 5.

    Returns:
        list[RetrievedChunk]: Documentos recuperados com score do re-ranker.
    """

    # Recall: Busca um número maior de documentos (padrão 20)
    # para garantir que a resposta esteja no conjunto.
    initial_k = Cfg.INITIAL_RETRIEVAL_K
    vector_store = _get_vector_store()

    # Executa a busca vetorial (FAISS)
    initial_results = vector_store.search(query, k=initial_k)

    if _is_latest_copom_query(query):
        seen_ids = {
            doc.metadata.get('chunk_id')
            for doc in initial_results
        }
        for doc in _latest_copom_decision_documents(vector_store):
            chunk_id = doc.metadata.get('chunk_id')
            if chunk_id not in seen_ids:
                initial_results.append(doc)
                seen_ids.add(chunk_id)

    if not initial_results:
        return []

    # Re-Ranking: Usa o Cross-Encoder para pontuar os documentos.
    reranker = _get_reranker()

    # Prepara os pares (Query, Doc) aplicáveis ao modelo.
    cross_encoder_inputs = [
        [query, doc.page_content] for doc in initial_results
    ]

    # Atribui scores de similaridade/relevância.
    scores = reranker.predict(cross_encoder_inputs)

    # Associa os scores aos documentos originais.
    scored_results: list[RetrievedChunk] = []
    for i, doc in enumerate(initial_results):
        scored_results.append(
            {
                'doc': doc,
                'score': float(scores[i]),
            }
        )

    # Ordena os resultados pelo score em ordem decrescente.
    # documentos mais relevantes primeiro.
    scored_results.sort(key=lambda doc: doc['score'], reverse=True)

    if _is_latest_copom_query(query):
        latest_results = [
            item for item in scored_results
            if item['doc'].metadata.get('document_type') == 'ata_copom'
            and item['doc'].metadata.get('reference_date') == max(
                str(doc.metadata['reference_date'])
                for doc in vector_store.documents
                if doc.metadata.get('document_type') == 'ata_copom' and doc.metadata.get('reference_date')
            )
        ]
        if latest_results:
            best_latest = latest_results[0]
            scored_results = [best_latest] + [item for item in scored_results if item is not best_latest]

    # Seleciona os top K solicitados pelo agente (padrão 5).
    return scored_results[:k]


def retrieve_context(query: str, k: int = 5) -> str:
    """Retorna contexto formatado para o prompt do LLM."""

    final_results = retrieve_chunks(query, k=k)

    if not final_results:
        return 'Nenhuma informação relevante encontrada nos documentos.'

    # Formatação da saída para o LLM
    formatted_output = []
    for index, item in enumerate(final_results, 1):
        doc = item['doc']
        score = item['score']

        # Extrai metadados para citar fontes.
        source = doc.metadata.get('source', 'Desconhecido')
        page = doc.metadata.get('page', '?')
        document_type = doc.metadata.get('document_type', 'documento')
        meeting_number = doc.metadata.get('meeting_number')
        reference_date = doc.metadata.get('reference_date')
        content = doc.page_content

        metadata_parts = [f'Tipo: {document_type}', f'Fonte: {source} (Pág. {page})']
        if meeting_number:
            metadata_parts.append(f'Reunião Copom: {meeting_number}')
        if reference_date:
            metadata_parts.append(f'Data de referência: {reference_date}')

        # Formata o trecho com metadados e score (debug only).
        formatted_output.append(
            f'--- Trecho {index} (Relevância: {score:.4f}) ---\n'
            f"{' | '.join(metadata_parts)}\n"
            f'Conteúdo: {content}'
        )

    return '\n\n'.join(formatted_output)
