"""Retrieval-Augmented Generation (RAG) over individual meeting transcripts.

Each meeting gets its own isolated ChromaDB collection ('meeting_<id>') so
questions for one meeting can never retrieve chunks from another meeting.
"""

import re
from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError
from sentence_transformers import SentenceTransformer

from backend.config import (
    CHROMA_DIR,
    EMBEDDING_MODEL,
    RAG_CHUNK_CHARS,
    RAG_CHUNK_OVERLAP,
    RAG_TOP_K,
)
from backend.pipeline.analyzer import split_text_into_chunks
from backend.pipeline.llm_provider import generate_text

RAG_QA_PROMPT = (
    "You are a helpful meeting assistant. Answer the user's question using ONLY "
    "the transcript excerpts provided below.\n\n"
    "Rules:\n"
    "- Do not invent facts, names, owners, or deadlines.\n"
    "- If the transcript excerpts do not contain the answer, reply exactly: "
    '"The meeting transcript does not contain enough information to answer that question."\n'
    "- Cite the supporting chunk references like [Chunk 0] in your answer when applicable."
)

_embedding_model: SentenceTransformer | None = None


class MeetingNotIndexedError(Exception):
    """Raised when a user asks a question for a meeting ID that has not been indexed."""


def get_embedding_model() -> SentenceTransformer:
    """Load and cache the local sentence-transformers embedding model on CPU."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    return _embedding_model


def get_chroma_client(persist_dir: Path | None = None) -> chromadb.ClientAPI:
    """Create a persistent local ChromaDB client."""
    target_dir = persist_dir or CHROMA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(target_dir))


def collection_name_for_meeting(meeting_id: str) -> str:
    """Map a meeting_id to a valid, isolated ChromaDB collection name."""
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", meeting_id.strip())
    if not safe_id:
        raise ValueError("Invalid meeting_id for RAG indexing.")
    # Chroma collection names must be 3-63 chars starting/ending with alphanumeric
    name = f"meeting_{safe_id}"[:63].strip("_-")
    if len(name) < 3:
        name = f"{name}_mtg"
    return name


def index_meeting_transcript(
    meeting_id: str,
    transcript: str,
    persist_dir: Path | None = None,
) -> dict:
    """Split, embed, and store one meeting's transcript in its own Chroma collection."""
    cleaned_transcript = transcript.strip()
    if not cleaned_transcript:
        raise ValueError("Cannot index an empty transcript.")

    chunks = split_text_into_chunks(
        cleaned_transcript,
        chunk_size=RAG_CHUNK_CHARS,
        overlap=RAG_CHUNK_OVERLAP,
    )
    collection_name = collection_name_for_meeting(meeting_id)
    client = get_chroma_client(persist_dir)

    # Replace any existing collection with the same meeting_id so chunks stay fresh
    try:
        client.delete_collection(name=collection_name)
    except (NotFoundError, ValueError):
        pass

    collection = client.create_collection(name=collection_name)

    model = get_embedding_model()
    embeddings = model.encode(chunks).tolist()

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"meeting_id": meeting_id, "chunk_index": i} for i in range(len(chunks))]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {
        "meeting_id": meeting_id,
        "collection_name": collection_name,
        "chunk_count": len(chunks),
    }


def retrieve_meeting_chunks(
    meeting_id: str,
    question: str,
    top_k: int = RAG_TOP_K,
    persist_dir: Path | None = None,
) -> list[dict]:
    """Retrieve the most relevant transcript chunks for a specific meeting_id."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    collection_name = collection_name_for_meeting(meeting_id)
    client = get_chroma_client(persist_dir)

    try:
        collection = client.get_collection(name=collection_name)
    except (NotFoundError, ValueError) as exc:
        raise MeetingNotIndexedError(
            f"Meeting '{meeting_id}' has not been indexed for Q&A yet."
        ) from exc

    total_docs = collection.count()
    if total_docs == 0:
        return []

    model = get_embedding_model()
    query_embedding = model.encode([cleaned_question]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, total_docs),
        include=["documents", "metadatas", "distances"],
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    retrieved: list[dict] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        retrieved.append(
            {
                "chunk_index": int((meta or {}).get("chunk_index", 0)),
                "text": doc,
                "distance": round(float(dist), 4),
            }
        )
    return retrieved


def answer_meeting_question(
    meeting_id: str,
    question: str,
    top_k: int = RAG_TOP_K,
    persist_dir: Path | None = None,
) -> dict:
    """Answer a question using ONLY retrieved transcript chunks from this meeting."""
    sources = retrieve_meeting_chunks(
        meeting_id=meeting_id,
        question=question,
        top_k=top_k,
        persist_dir=persist_dir,
    )

    if not sources:
        return {
            "meeting_id": meeting_id,
            "question": question.strip(),
            "answer": "The meeting transcript does not contain enough information to answer that question.",
            "sources": [],
        }

    context_block = "\n\n".join(
        f"[Chunk {src['chunk_index']}]\n{src['text']}" for src in sources
    )
    user_prompt = (
        f"Transcript excerpts:\n{context_block}\n\n"
        f"User question: {question.strip()}"
    )

    answer = generate_text(RAG_QA_PROMPT, user_prompt, temperature=0.1, max_tokens=500)
    return {
        "meeting_id": meeting_id,
        "question": question.strip(),
        "answer": answer,
        "sources": sources,
    }


def delete_meeting_index(meeting_id: str, persist_dir: Path | None = None) -> None:
    """Delete a meeting's isolated ChromaDB collection if it exists."""
    collection_name = collection_name_for_meeting(meeting_id)
    client = get_chroma_client(persist_dir)
    try:
        client.delete_collection(name=collection_name)
    except (NotFoundError, ValueError):
        pass

