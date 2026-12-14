"""Feature extraction for the CatBoost-based routing policy."""

import threading
from typing import Any

import numpy as np
import tiktoken

from ragroute.bm25 import BM25Scorer
from ragroute.statistics import FeatureStats
from ragroute.text import STOPWORDS, words
from ragroute.types import EncoderFeatures, RoutingFeatures, StaticFeatures


class BoostingFeatureExtractor:
    """Compute static (X1) and local-encoder (X2) routing features.

    Args:
        encoder_name: Hugging Face id of the local sentence encoder (X2).
        query_instruction: Prefix added to the query before encoding (bge v1.5 retrieval instruction).
        max_length: Max tokens per text for the encoder.
        device: ``"cpu"``, ``"cuda"`` or ``None`` (CUDA if available).
        tokenizer: tiktoken encoding used for token counts (X1).
        bm25: BM25 scorer; a default ``BM25Scorer()`` is used if not given.
    """

    def __init__(
        self,
        encoder_name: str = "BAAI/bge-small-en-v1.5",
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        max_length: int = 512,
        device: str | None = None,
        tokenizer: str = "o200k_base",
        bm25: BM25Scorer | None = None,
    ) -> None:
        if max_length <= 0:
            raise ValueError("max_length must be greater than 0")

        self.encoder_name = encoder_name
        self.requested_device = device
        self.device: str | None = None
        self.query_instruction = query_instruction
        self.max_length = max_length
        self.tokenizer: tiktoken.Encoding = tiktoken.get_encoding(tokenizer)
        self.bm25 = bm25 if bm25 is not None else BM25Scorer()
        self._torch: Any = None
        self.encoder_tokenizer: Any = None
        self.encoder: Any = None
        self._lock = threading.Lock()

    def load_encoder(self) -> None:
        """Load the local encoder (X2). Called lazily, so X1 works without PyTorch or a model download."""
        if self.encoder is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = self.requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder_tokenizer = AutoTokenizer.from_pretrained(self.encoder_name)
        self.encoder = AutoModel.from_pretrained(self.encoder_name).eval().to(self.device)

    def static_features(self, query: str, documents: list[str]) -> StaticFeatures:
        """X1: query and document statistics, word overlap and BM25."""
        query_words = words(query)
        query_content = {word for word in query_words if word not in STOPWORDS}

        document_token_counts = [len(self.tokenizer.encode(document)) for document in documents]
        lexical_overlap = [
            len(query_content & set(words(document))) / max(len(query_content), 1)
            for document in documents
        ]

        lexical_stats = FeatureStats.from_values(lexical_overlap)
        bm25_stats = FeatureStats.from_values(self.bm25.score(query, documents))

        return {
            "n_docs": len(documents),
            "q_tokens": len(self.tokenizer.encode(query)),
            "q_words": len(query_words),
            "q_ttr": len(set(query_words)) / max(len(query_words), 1),
            "q_digits": sum(character.isdigit() for character in query),
            "q_avg_word_len": (
                float(np.mean([len(word) for word in query_words])) if query_words else 0.0
            ),
            "q_questions": query.count("?"),
            "ctx_tokens": sum(document_token_counts),
            "doc_tok_mean": float(np.mean(document_token_counts)) if document_token_counts else 0.0,
            "doc_tok_max": max(document_token_counts) if document_token_counts else 0,
            "doc_tok_std": float(np.std(document_token_counts)) if document_token_counts else 0.0,
            "lex_max": lexical_stats.maximum,
            "lex_mean": lexical_stats.mean,
            "lex_min": lexical_stats.minimum,
            "lex_std": lexical_stats.std,
            "lex_gap12": lexical_stats.gap12,
            "bm25_max": bm25_stats.maximum,
            "bm25_mean": bm25_stats.mean,
            "bm25_min": bm25_stats.minimum,
            "bm25_std": bm25_stats.std,
            "bm25_gap12": bm25_stats.gap12,
        }

    def encoder_features(self, query: str, documents: list[str]) -> EncoderFeatures:
        """X2: query-document and document-document cosine similarities from the local encoder."""
        texts = [self.query_instruction + query, *documents]

        with self._lock:
            self.load_encoder()
        with self._lock, self._torch.no_grad():
            batch = self.encoder_tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            cls_embeddings = self.encoder(**batch).last_hidden_state[:, 0]
            embeddings = (
                self._torch.nn.functional.normalize(cls_embeddings, dim=-1).cpu().numpy()
            )

        query_embedding = embeddings[0]
        document_embeddings = embeddings[1:]
        query_similarities = document_embeddings @ query_embedding
        similarity_stats = FeatureStats.from_values(query_similarities)

        document_similarity_matrix = document_embeddings @ document_embeddings.T
        upper_triangle = np.triu_indices(len(documents), k=1)
        document_document_mean = (
            float(document_similarity_matrix[upper_triangle].mean())
            if len(documents) > 1
            else 1.0
        )

        return {
            "cosL_max": similarity_stats.maximum,
            "cosL_mean": similarity_stats.mean,
            "cosL_min": similarity_stats.minimum,
            "cosL_std": similarity_stats.std,
            "cosL_gap12": similarity_stats.gap12,
            "cosL_n_above_06": int((query_similarities > 0.6).sum()),
            "docdocL_cos_mean": document_document_mean,
        }

    def extract(self, task_name: str, query: str, documents: list[str]) -> RoutingFeatures:
        """Return one complete, typed feature row (X1 + X2 + task) for a routing request."""
        normalized_documents = [str(document) for document in documents]
        return {
            **self.static_features(query, normalized_documents),
            **self.encoder_features(query, normalized_documents),
            "task": task_name,
        }
