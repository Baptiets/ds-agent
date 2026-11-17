from langchain_core.embeddings import DeterministicFakeEmbedding

from ds_agent.rag import EmbeddingRetriever, TfidfRetriever, build_retriever, chunk_text

DOC = """# Dictionnaire

## prix
Prix de vente unitaire en euros, hors taxes.

## quantite
Nombre d'articles vendus dans la commande.

## region
Région de livraison du client."""


def test_chunk_text_respects_max_size():
    chunks = chunk_text(DOC, max_chars=80)
    assert len(chunks) >= 3
    assert all(len(c) <= 120 for c in chunks)


def test_tfidf_finds_relevant_passage():
    retriever = TfidfRetriever(chunk_text(DOC, max_chars=80))
    best = retriever.search("prix en euros", k=1)[0]
    assert "prix" in best.text


def test_tfidf_returns_nothing_for_unrelated_query():
    retriever = TfidfRetriever(chunk_text(DOC, max_chars=80))
    assert retriever.search("xylophone", k=3) == []


def test_build_retriever_with_embeddings():
    retriever = build_retriever(DOC, embeddings=DeterministicFakeEmbedding(size=32))
    assert isinstance(retriever, EmbeddingRetriever)
    assert len(retriever.search("prix", k=2)) <= 2
