"""A lightweight Okapi BM25 scorer for request-local document collections."""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ragroute.text import STOPWORDS, words

Float64Array = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BM25Scorer:
    """Compute Okapi BM25 scores for a query against a list of documents.

    IDF is calculated from the supplied documents only, matching the original
    router feature implementation. The scorer is stateless and can be reused.
    """

    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        if self.k1 <= 0:
            raise ValueError("k1 must be greater than 0")
        if not 0.0 <= self.b <= 1.0:
            raise ValueError("b must be between 0 and 1 inclusive")

    def score(self, query: str, documents: Sequence[str]) -> Float64Array:
        """Return one BM25 score per document, in the original document order."""
        tokenized_documents = [words(document) for document in documents]
        n_documents = len(tokenized_documents)

        if n_documents == 0:
            return np.zeros(0, dtype=np.float64)

        document_lengths = [len(document) for document in tokenized_documents]
        average_document_length = float(np.mean(document_lengths)) or 1.0
        query_terms = {token for token in words(query) if token not in STOPWORDS}

        document_frequency: Counter[str] = Counter(
            token
            for document in tokenized_documents
            for token in set(document)
        )

        scores = np.zeros(n_documents, dtype=np.float64)

        for document_index, document in enumerate(tokenized_documents):
            term_frequency = Counter(document)
            document_length = document_lengths[document_index]

            for term in query_terms:
                frequency = term_frequency.get(term, 0)
                if frequency == 0:
                    continue

                n_containing_term = document_frequency[term]
                inverse_document_frequency = math.log(
                    1.0 + (n_documents - n_containing_term + 0.5) / (n_containing_term + 0.5)
                )
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * document_length / average_document_length
                )
                scores[document_index] += (
                    inverse_document_frequency * frequency * (self.k1 + 1.0) / denominator
                )

        return scores
