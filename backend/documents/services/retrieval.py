"""Hybrid retrieval over the report_chunks Qdrant collection.

Combines dense (semantic, bge-m3) and sparse (lexical, BM25) search in a single
Qdrant query, fused server-side with Reciprocal Rank Fusion (RRF), with optional
metadata filtering by year / document type / language.

This module is the single source of truth for retrieval: the `search` management
command and, later, the agent's retriever tool both call `HybridRetriever.search`.
The query is embedded with the exact same models used at ingestion time, otherwise
query and index vectors would not be comparable.
"""

import json
import os
import re
import threading
import time

import requests

from documents.services.agent.prompt_registry import render_prompt
from fastembed import SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    Prefetch,
    SparseVector,
)
from documents.services.ollama_config import get_ollama_base_url

# Every LLM and embedding request uses the configured remote Ollama server.
# OLLAMA_REMOTE_ONLY prevents an accidental fallback to this Mac.
OLLAMA_BASE_URL = get_ollama_base_url()
OLLAMA_URL = f"{OLLAMA_BASE_URL}/api/embed"
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
DENSE_MODEL = "bge-m3"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "jinaai/jina-reranker-v2-base-multilingual"  # multilingual FR+EN
CHAT_MODEL = "qwen3.5:9b"
OLLAMA_RETRIEVAL_TIMEOUT = float(
    os.environ.get("OLLAMA_RETRIEVAL_TIMEOUT_SECONDS", "8")
)
OLLAMA_RETRIEVAL_BACKOFF = float(
    os.environ.get("OLLAMA_RETRIEVAL_BACKOFF_SECONDS", "120")
)

# How many candidates each branch pulls before fusion. Larger than top_k so RRF
# has a real pool to re-rank; each branch surfaces different candidates.
PREFETCH_LIMIT = 20
# Candidate pool size for the advanced pipeline before rerank/MMR trims to top_k.
ADVANCED_POOL = 20


class HybridRetriever:
    def __init__(self):
        self.client = QdrantClient(url=os.environ.get("QDRANT_URL", "http://localhost:6333"))
        # v2 collection: table-aware chunks with section_type / scope / is_table metadata.
        self.collection = os.environ.get("QDRANT_COLLECTION", "report_chunks_v2")
        self.sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
        self._reranker = None  # lazy-loaded (downloads a model on first use)
        self._reranker_lock = threading.Lock()
        self._ollama_backoff_until = 0.0
        self._ollama_state_lock = threading.Lock()

    @property
    def reranker(self):
        if self._reranker is None:
            # Several multi-hop branches can reach the advanced retriever at
            # once. Load the local model exactly once instead of racing two
            # Hugging Face downloads/ONNX sessions in the same process.
            with self._reranker_lock:
                if self._reranker is None:
                    self._reranker = TextCrossEncoder(model_name=RERANK_MODEL)
        return self._reranker

    def _embed_dense(self, text):
        # keep_alive: bge-m3 is called on every single search, so letting it idle
        # out (Ollama's 5-minute default) means the next query pays a ~seconds-long
        # reload on top of embedding a few words.
        if self._ollama_in_backoff():
            raise requests.ConnectionError("remote Ollama is temporarily unavailable")
        try:
            response = requests.post(
                OLLAMA_URL,
                json={"model": DENSE_MODEL, "input": text, "keep_alive": "30m"},
                timeout=OLLAMA_RETRIEVAL_TIMEOUT,
            )
            response.raise_for_status()
            return response.json()["embeddings"][0]
        except (requests.RequestException, KeyError, TypeError, ValueError):
            self._mark_ollama_unavailable()
            raise

    def _ollama_in_backoff(self):
        with self._ollama_state_lock:
            return time.monotonic() < self._ollama_backoff_until

    def _mark_ollama_unavailable(self):
        with self._ollama_state_lock:
            self._ollama_backoff_until = max(
                self._ollama_backoff_until,
                time.monotonic() + OLLAMA_RETRIEVAL_BACKOFF,
            )

    def _embed_sparse(self, text):
        vector = next(self.sparse_model.embed([text]))
        return SparseVector(indices=vector.indices.tolist(), values=vector.values.tolist())

    def _build_filter(self, years=None, document_types=None, language=None, document_ids=None,
                      section_types=None, scopes=None, is_table=None):
        conditions = []
        if years:
            conditions.append(FieldCondition(key="year", match=MatchAny(any=list(years))))
        if document_types:
            conditions.append(FieldCondition(key="document_type", match=MatchAny(any=list(document_types))))
        if language:
            conditions.append(FieldCondition(key="language", match=MatchValue(value=language)))
        if document_ids:
            conditions.append(FieldCondition(key="document_id", match=MatchAny(any=list(document_ids))))
        if section_types:
            conditions.append(FieldCondition(key="section_type", match=MatchAny(any=list(section_types))))
        if scopes:
            conditions.append(FieldCondition(key="scope", match=MatchAny(any=list(scopes))))
        if is_table is not None:
            conditions.append(FieldCondition(key="is_table", match=MatchValue(value=is_table)))
        return Filter(must=conditions) if conditions else None

    def search(self, query, top_k=5, years=None, document_types=None, language=None, document_ids=None,
               section_types=None, scopes=None, is_table=None):
        """Return the top_k most relevant chunks as a list of dicts.

        years / document_types / document_ids / section_types / scopes: OR filters.
        language: single value ('fr' or 'en'). is_table: True/False to (de)select tables.
        """
        query_filter = self._build_filter(years, document_types, language, document_ids,
                                           section_types, scopes, is_table)
        sparse_vector = self._embed_sparse(query)
        try:
            dense_vector = self._embed_dense(query)
        except (requests.RequestException, KeyError, TypeError, ValueError):
            dense_vector = None

        if dense_vector is None:
            response = self.client.query_points(
                collection_name=self.collection,
                query=sparse_vector,
                using="sparse",
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        else:
            response = self.client.query_points(
                collection_name=self.collection,
                prefetch=[
                    Prefetch(query=dense_vector, using="dense", limit=PREFETCH_LIMIT, filter=query_filter),
                    Prefetch(query=sparse_vector, using="sparse", limit=PREFETCH_LIMIT, filter=query_filter),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )

        results = []
        for point in response.points:
            payload = point.payload
            results.append({
                "id": point.id,
                "score": point.score,
                "document_id": payload.get("document_id"),
                "year": payload.get("year"),
                "document_type": payload.get("document_type"),
                "language": payload.get("language"),
                "page_number": payload.get("page_number"),
                "section": payload.get("section"),
                "section_type": payload.get("section_type"),
                "scope": payload.get("scope"),
                "is_table": payload.get("is_table"),
                "content_text": payload.get("content_text"),
            })
        return results

    # ----------------------------------------------------------------------- #
    # Advanced retrieval: Query Fusion + Re-ranking + MMR
    # ----------------------------------------------------------------------- #
    def search_advanced(self, query, top_k=5, years=None, document_types=None, language=None,
                        document_ids=None, section_types=None, scopes=None,
                        n_variants=3, use_mmr=True, mmr_lambda=0.7):
        """Best-quality retrieval: multi-query fusion → cross-encoder rerank → MMR.

        - Query Fusion: paraphrase the question N ways and fuse candidates (recall).
        - Rerank: a cross-encoder re-scores relevance (fixes 'right chunk, wrong rank').
        - MMR: drop near-duplicates for a diverse final set.
        """
        pool = self._fused_pool(query, years, document_types, language, document_ids,
                                section_types, scopes, n_variants)
        if not pool:
            return []
        # In degraded sparse-only mode, avoid loading/running the heavy local
        # cross-encoder. BM25 scores plus MMR keep the answer available while
        # the remote dense service is down. Full hybrid mode still reranks.
        ranked = pool if self._ollama_in_backoff() else self._rerank(query, pool)
        if use_mmr:
            ranked = self._mmr(ranked, top_k, mmr_lambda)
        return ranked[:top_k]

    def _fused_pool(self, query, years, document_types, language, document_ids,
                    section_types, scopes, n_variants):
        """Retrieve for the query + N paraphrases; fuse by reciprocal rank; dedup by id."""
        pool_limit = 6 if self._ollama_in_backoff() else ADVANCED_POOL
        queries = [query] + self._paraphrase(query, n_variants)
        scores, keep = {}, {}
        for q in queries:
            hits = self.search(q, top_k=pool_limit, years=years, document_types=document_types,
                               language=language, document_ids=document_ids,
                               section_types=section_types, scopes=scopes)
            for rank, h in enumerate(hits, 1):
                scores[h["id"]] = scores.get(h["id"], 0.0) + 1.0 / (60 + rank)  # RRF, k=60
                keep[h["id"]] = h
        ordered_ids = sorted(scores, key=scores.get, reverse=True)[:pool_limit]
        return [keep[i] for i in ordered_ids]

    def _paraphrase(self, query, n):
        """Ask qwen3.5 for N alternative phrasings (JSON, thinking disabled)."""
        if n <= 0:
            return []
        if self._ollama_in_backoff():
            return []
        prompt = render_prompt(
            "retrieval_query_variants", COUNT=n, QUERY=query
        )
        try:
            resp = requests.post(OLLAMA_CHAT_URL, json={
                "model": CHAT_MODEL, "messages": [{"role": "user", "content": prompt}],
                "format": "json", "think": False, "stream": False, "keep_alive": "30m",
                "options": {"temperature": 0.3, "num_predict": 256},
            }, timeout=OLLAMA_RETRIEVAL_TIMEOUT)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.MULTILINE)
            variants = json.loads(content).get("variants", [])
            return [v for v in variants if isinstance(v, str)][:n]
        except (requests.RequestException, json.JSONDecodeError, KeyError, TypeError):
            self._mark_ollama_unavailable()
            return []  # fusion degrades gracefully to plain hybrid search

    def _rerank(self, query, chunks):
        """Re-score chunks with a cross-encoder; return them sorted by relevance."""
        docs = [c["content_text"] for c in chunks]
        scores = list(self.reranker.rerank(query, docs))
        for c, s in zip(chunks, scores):
            c["rerank_score"] = float(s)
        return sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)

    def _mmr(self, chunks, top_k, lam):
        """Maximal Marginal Relevance on rerank scores + lexical overlap for diversity."""
        selected, candidates = [], list(chunks)
        raw_scores = [c.get("rerank_score", c.get("score", 0.0)) for c in chunks]
        low, high = min(raw_scores, default=0.0), max(raw_scores, default=0.0)
        # Cross-encoder logits are unbounded and commonly negative. Normalize
        # them before combining relevance with the bounded [0, 1] Jaccard
        # penalty, otherwise mmr_lambda has no stable meaning across queries.
        relevance_by_id = {
            c["id"]: ((score - low) / (high - low) if high > low else 1.0)
            for c, score in zip(chunks, raw_scores)
        }
        while candidates and len(selected) < top_k:
            best, best_val = None, None
            for c in candidates:
                relevance = relevance_by_id[c["id"]]
                diversity = max((self._overlap(c, s) for s in selected), default=0.0)
                val = lam * relevance - (1 - lam) * diversity
                if best_val is None or val > best_val:
                    best, best_val = c, val
            selected.append(best)
            candidates.remove(best)
        return selected

    @staticmethod
    def _overlap(a, b):
        """Cheap lexical similarity (Jaccard on word sets) to penalise near-duplicates."""
        wa = set(a["content_text"].lower().split())
        wb = set(b["content_text"].lower().split())
        if not wa or not wb:
            return 0.0
        return len(wa & wb) / len(wa | wb)
