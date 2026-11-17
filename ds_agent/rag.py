"""Mini-RAG sur le dictionnaire de données (description des colonnes, unités, règles métier).

Deux modes de recherche :
- TF-IDF (scikit-learn) : par défaut, gratuit et hors ligne ;
- embeddings (n'importe quel `Embeddings` LangChain, ex. OpenAIEmbeddings) : recherche sémantique.

Volontairement sans base vectorielle : pour quelques dizaines de passages, une similarité
cosinus en NumPy suffit. Savoir dire « pourquoi je n'ai pas mis de base vectorielle » est
une bonne réponse d'entretien.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class Passage:
    text: str
    score: float


def chunk_text(text: str, max_chars: int = 600) -> list[str]:
    """Découpe un texte (markdown ou brut) en passages.

    On coupe d'abord sur les titres markdown et les lignes vides, puis on regroupe
    les petits blocs jusqu'à `max_chars`.
    """
    blocks = [b.strip() for b in re.split(r"\n(?=#)|\n\s*\n", text) if b.strip()]
    chunks: list[str] = []
    current = ""
    for block in blocks:
        if current and len(current) + len(block) + 1 > max_chars:
            chunks.append(current)
            current = block
        else:
            current = f"{current}\n{block}" if current else block
    if current:
        chunks.append(current)
    return chunks


class Retriever(Protocol):
    def search(self, query: str, k: int = 3) -> list[Passage]: ...


class TfidfRetriever:
    def __init__(self, chunks: list[str]):
        if not chunks:
            raise ValueError("Aucun passage à indexer.")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(chunks)

    def search(self, query: str, k: int = 3) -> list[Passage]:
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        return _top_k(self.chunks, scores, k)


class EmbeddingRetriever:
    """Recherche sémantique avec un modèle d'embeddings LangChain."""

    def __init__(self, chunks: list[str], embeddings):
        if not chunks:
            raise ValueError("Aucun passage à indexer.")
        self.chunks = chunks
        self.embeddings = embeddings
        self.matrix = _normalize(np.asarray(embeddings.embed_documents(chunks), dtype=float))

    def search(self, query: str, k: int = 3) -> list[Passage]:
        q = _normalize(np.asarray([self.embeddings.embed_query(query)], dtype=float))[0]
        return _top_k(self.chunks, self.matrix @ q, k)


def build_retriever(text: str, embeddings=None) -> Retriever:
    chunks = chunk_text(text)
    return EmbeddingRetriever(chunks, embeddings) if embeddings is not None else TfidfRetriever(chunks)


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def _top_k(chunks: list[str], scores: np.ndarray, k: int) -> list[Passage]:
    order = np.argsort(scores)[::-1][:k]
    return [Passage(chunks[i], float(scores[i])) for i in order if scores[i] > 0]
