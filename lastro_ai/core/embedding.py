#!/usr/bin/env python
# encoding: utf-8

# ------------------------------------------------------------------------------
#  Name: embedding.py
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

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import faiss
from langchain_core.documents import Document
from loguru import logger
import numpy as np
from sentence_transformers import SentenceTransformer as st

from lastro_ai import config as Cfg

VECTOR_STORE_SCHEMA_VERSION = 1


class VectorStore:
    """Gerencia o armazenamento vetorial (FAISS) e recuperação de documentos.

    Attributes:
        model (SentenceTransformer): Modelo de embeddings.
        index (faiss.Index): Índice FAISS para busca vetorial.
        documents (list): Lista de documentos associados aos vetores.

    Methods:
        save_vector_store(directory): Salva o índice e os documentos.
        load_vector_store(directory): Carrega o índice e os documentos.
        add_documents(documents): Gera embeddings e adiciona ao índice FAISS.
        search(query, k): Busca os k documentos mais similares.
    """

    def __init__(self, model_name: str) -> None:
        """Inicializa o VectorStore com o modelo de embeddings.

        Args:
            model_name (str): Nome do modelo de embeddings.
        """

        self.model_name = model_name
        self.model = st(model_name)
        logger.info(f'Modelo carregado no dispositivo: {self.model.device}')
        logger.info(f'Modelo utilizado: {model_name}')

        self.index = None
        self.documents = []
        self.document_ids: set[str] = set()

    @staticmethod
    def _normalize_document(document: Document | str) -> Document:
        """Converte strings em Document e garante metadados mutáveis."""

        if hasattr(document, 'page_content'):
            metadata = dict(getattr(document, 'metadata', {}) or {})
            return Document(page_content=document.page_content, metadata=metadata)

        return Document(page_content=str(document), metadata={})

    @staticmethod
    def _document_id(document: Document) -> str:
        """Cria um identificador determinístico para deduplicação de chunks."""

        metadata = document.metadata or {}
        source = str(metadata.get('source', ''))
        page = str(metadata.get('page', ''))
        content = document.page_content or ''
        payload = '\n'.join([source, page, content])

        return hashlib.sha256(payload.encode('utf-8')).hexdigest()

    def _refresh_document_ids(self) -> None:
        """Recalcula IDs e grava nos metadados dos documentos carregados."""

        self.document_ids = set()
        for document in self.documents:
            doc_id = document.metadata.get('chunk_id') or self._document_id(document)
            document.metadata['chunk_id'] = doc_id
            self.document_ids.add(doc_id)

    def _compact_duplicate_documents(self) -> None:
        """Remove chunks duplicados preservando a primeira ocorrência e seu vetor."""

        if self.index is None or not self.documents:
            return

        seen_ids = set()
        unique_documents = []
        unique_vectors = []
        duplicate_count = 0

        for index, document in enumerate(self.documents):
            doc_id = document.metadata.get('chunk_id') or self._document_id(document)
            document.metadata['chunk_id'] = doc_id

            if doc_id in seen_ids:
                duplicate_count += 1
                continue

            seen_ids.add(doc_id)
            unique_documents.append(document)
            unique_vectors.append(self.index.reconstruct(index))

        if duplicate_count == 0:
            return

        compact_index = faiss.IndexFlatL2(self.index.d)
        compact_index.add(np.asarray(unique_vectors, dtype='float32'))

        self.index = compact_index
        self.documents = unique_documents
        self.document_ids = seen_ids

        logger.warning(f'Removidos {duplicate_count} chunks duplicados do VectorStore carregado.')

    def _manifest(self) -> dict[str, Any]:
        """Monta metadados de compatibilidade do índice persistido."""

        dimension = self.index.d if self.index is not None else None

        return {
            'schema_version': VECTOR_STORE_SCHEMA_VERSION,
            'embedding_model_name': self.model_name,
            'embedding_dimension': dimension,
            'document_count': len(self.documents),
        }

    @staticmethod
    def _serialize_document(document: Document) -> str:
        return json.dumps(
            {
                'page_content': document.page_content,
                'metadata': document.metadata or {},
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _deserialize_document(line: str) -> Document:
        payload = json.loads(line)
        return Document(
            page_content=payload.get('page_content', ''),
            metadata=payload.get('metadata', {}) or {},
        )

    def save_vector_store(self, directory: Path) -> None:
        """Persiste o estado atual do armazenamento vetorial em disco.

        Salva o índice FAISS (estrutura de busca vetorial) e a lista de documentos
        associados (metadados e conteúdo) no diretório especificado. Isso permite
        que o conhecimento acumulado seja recarregado posteriormente sem necessidade
        de reprocessamento.

        Args:
            directory (Path): Caminho do diretório onde os arquivos de índice e
                              documentos serão salvos.
        """

        # Garante que o diretório de destino exista.
        directory.mkdir(parents=True, exist_ok=True)

        if self.index is None:
            logger.warning('VectorStore vazio; nada para salvar.')
            return

        faiss.write_index(self.index, str(directory / Cfg.VECTOR_STORE_INDEX_NAME))

        docs_path = directory / Cfg.VECTOR_STORE_DOCS_JSONL_NAME
        with open(docs_path, 'w', encoding='utf-8') as file:
            for document in self.documents:
                file.write(self._serialize_document(document) + '\n')

        manifest_path = directory / Cfg.VECTOR_STORE_MANIFEST_NAME
        with open(manifest_path, 'w', encoding='utf-8') as file:
            json.dump(self._manifest(), file, ensure_ascii=False, indent=2)

        logger.info(f'VectorStore salvo em {directory}')

    def _load_documents(self, directory: Path) -> list[Document]:
        jsonl_path = directory / Cfg.VECTOR_STORE_DOCS_JSONL_NAME
        legacy_pickle_path = directory / Cfg.VECTOR_STORE_DOCS_NAME

        if jsonl_path.exists():
            with open(jsonl_path, encoding='utf-8') as file:
                return [self._deserialize_document(line) for line in file if line.strip()]

        if legacy_pickle_path.exists():
            logger.warning('Carregando documentos em formato legado pickle; salve novamente para migrar para JSONL.')
            with open(legacy_pickle_path, 'rb') as file:
                return pickle.load(file)

        return []

    def _validate_manifest(self, directory: Path) -> None:
        manifest_path = directory / Cfg.VECTOR_STORE_MANIFEST_NAME
        if not manifest_path.exists():
            logger.warning('Manifesto do VectorStore não encontrado; validação limitada.')
            return

        with open(manifest_path, encoding='utf-8') as file:
            manifest = json.load(file)

        stored_model = manifest.get('embedding_model_name')
        if stored_model and stored_model != self.model_name:
            raise ValueError(
                f'Índice criado com embedding model "{stored_model}", '
                f'mas a configuração atual usa "{self.model_name}". Reconstrua o banco vetorial.'
            )

        stored_dimension = manifest.get('embedding_dimension')
        if self.index is not None and stored_dimension and stored_dimension != self.index.d:
            raise ValueError(
                f'Dimensão do manifesto ({stored_dimension}) diverge do índice FAISS ({self.index.d}).'
            )

    def load_vector_store(self, directory: Path) -> None:
        """Restaura o estado do armazenamento vetorial a partir do disco.

        Tenta carregar o índice FAISS e a lista de documentos associados do
        diretório especificado. Se os arquivos necessários existirem, o estado
        interno (índice e documentos) é atualizado; caso contrário, emite um
        aviso e mantém o estado atual.

        Args:
            directory (Path): Caminho do diretório contendo os arquivos de
                              persistência do VectorStore.
        """

        index_path = directory / Cfg.VECTOR_STORE_INDEX_NAME
        jsonl_path = directory / Cfg.VECTOR_STORE_DOCS_JSONL_NAME
        legacy_docs_path = directory / Cfg.VECTOR_STORE_DOCS_NAME

        if index_path.exists() and (jsonl_path.exists() or legacy_docs_path.exists()):
            self.index = faiss.read_index(str(index_path))
            self.documents = self._load_documents(directory)
            self._validate_manifest(directory)
            self._refresh_document_ids()
            self._compact_duplicate_documents()

            if self.index.ntotal != len(self.documents):
                raise ValueError(
                    f'Índice FAISS tem {self.index.ntotal} vetores, '
                    f'mas há {len(self.documents)} documentos persistidos.'
                )

            logger.info(f'VectorStore carregado de {directory}')
        else:
            logger.warning('Nenhum índice encontrado para carregar.')

    def add_documents(self, documents: list[Document] | list[str]) -> None:
        """Processa e indexa uma lista de documentos no armazenamento vetorial.

        Recebe documentos brutos (texto ou objetos Document), gera seus embeddings
        utilizando o modelo carregado e os adiciona ao índice FAISS. Se o índice
        ainda não existir, ele será inicializado com a dimensão correta.

        Args:
            documents (list[Document] | list[str]): Lista de documentos ou strings
                                                    para serem vetorizados e armazenados.
        """

        if not documents:
            return

        # Garante que documents seja uma lista.
        if not isinstance(documents, list):
            documents = [documents]

        normalized_documents = []
        for document in documents:
            normalized = self._normalize_document(document)
            doc_id = normalized.metadata.get('chunk_id') or self._document_id(normalized)
            normalized.metadata['chunk_id'] = doc_id

            if doc_id in self.document_ids:
                continue

            normalized_documents.append(normalized)

        if not normalized_documents:
            logger.info('Nenhum documento novo para adicionar ao índice.')
            return

        texts = [doc.page_content for doc in normalized_documents]

        logger.info(f'Gerando embeddings para {len(normalized_documents)} documentos novos...')
        embeddings = self.model.encode(texts, normalize_embeddings=True)

        # Inicializa o índice se necessário.
        dimension = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatL2(dimension)
        elif self.index.d != dimension:
            raise ValueError(
                f'Dimensão dos embeddings ({dimension}) diverge do índice existente ({self.index.d}).'
            )

        self.index.add(embeddings)
        self.documents.extend(normalized_documents)
        self.document_ids.update(doc.metadata['chunk_id'] for doc in normalized_documents)

        logger.info(f'Total de documentos no índice: {self.index.ntotal}')

    def search(self, query: str, k: int = 3) -> list:
        """Realiza uma busca semântica no índice vetorial.

        Converte a consulta em um vetor de embeddings e utiliza a similaridade
        de cosseno (via vetores normalizados e distância L2) para recuperar
        os documentos mais relevantes do índice.

        Args:
            query (str): Texto da consulta ou pergunta.
            k (int): Número de documentos a serem retornados.
                     Padrão é 3.

        Returns:
            list: Lista dos documentos mais similares encontrados.
        """

        if self.index is None or self.index.ntotal == 0:
            return []

        # Normaliza o vetor da query para corresponder aos vetores
        # normalizados do índice (Simulando Cosine Similarity).
        query_vector = self.model.encode([query], normalize_embeddings=True)
        _, indices = self.index.search(query_vector, min(k, self.index.ntotal))

        results = []
        for index in indices[0]:
            if index != -1 and index < len(self.documents):
                results.append(self.documents[index])

        return results
