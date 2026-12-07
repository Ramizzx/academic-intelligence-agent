"""Section-level retrieval in Chroma with offline and provider embeddings."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import chromadb
from chromadb.config import Settings
from pydantic import BaseModel, ConfigDict, Field
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

DEFAULT_KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "knowledge_base"
LOCAL_MODE = "Offline · concept-weighted TF-IDF in Chroma"
PROVIDER_MODE = "Live · provider embeddings in Chroma"
LOCAL_MIN_SIMILARITY = 0.14
PROVIDER_MIN_SIMILARITY = 0.28

STOP_WORDS = sorted(ENGLISH_STOP_WORDS | {
    "academic", "demonstration", "demo", "fictional", "guideline", "guidelines",
    "learner", "learners", "policy", "policies", "process", "team",
})

CONCEPTS = {
    r"\b(?:present|presence|attended|attend|absences?|absent)\b": "attendance",
    r"\b(?:recordings?|replays?|on.demand|playback)\b": "recorded",
    r"\b(?:homework|coursework|deliverables?|submissions?)\b": "assignment",
    r"\b(?:late|past due|unsubmitted|missing work)\b": "overdue",
    r"\b(?:extensions?|extra time|more time|new deadline)\b": "extension",
    r"\b(?:repeat|second try|retry|retakes?)\b": "retake",
    r"\b(?:quiz(?:zes)?|tests?|exams?)\b": "assessment",
    r"\b(?:pass mark|passing score|passing grade|minimum grade)\b": "passmark",
    r"\b(?:coaches?|mentors?|advisers?)\b": "mentor",
    r"\b(?:outreach|contact|reaching out)\b": "outreach",
    r"\b(?:certification|credential|certificate|graduate)\b": "certificate",
    r"\b(?:helpdesk|help desk|support requests?|tickets?)\b": "ticket",
    r"\b(?:handoff|escalate|escalation|escalated)\b": "escalation",
    r"\b(?:log|logged|logging|records?|recording|recorded)\b": "record",
    r"\b(?:finish|finishing|completed|complete|graduation)\b": "completion",
    r"\b(?:briefings?|stakeholder updates?)\b": "briefing",
    r"\b(?:withdrawals?|dropouts?|drop out)\b": "dropout",
}


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    topic: str
    title: str
    section: str
    text: str


class PolicyHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    topic: str
    title: str
    section: str
    text: str
    score: float = Field(ge=0, le=1)
    retrieval_mode: str


def load_policy_chunks(directory: Path | str = DEFAULT_KNOWLEDGE_DIR) -> list[PolicyChunk]:
    """Create a retrievable chunk per Markdown section and keep its source metadata."""
    chunks = []
    for path in sorted(Path(directory).glob("*.md")):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if not lines or not lines[0].startswith("# "):
            raise ValueError(f"Policy {path.name} must begin with a title")
        title = lines[0][2:].strip()
        sections = re.split(r"(?m)^## (.+)$", "\n".join(lines[1:]))
        for section, body in zip(sections[1::2], sections[2::2], strict=True):
            section = section.strip()
            if not body.strip():
                continue
            slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
            chunks.append(PolicyChunk(f"{path.stem}:{slug}", path.stem, title, section, body.strip()))
    if not chunks:
        raise ValueError("The policy knowledge base has no Markdown sections")
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("The policy knowledge base has duplicate section identifiers")
    return chunks


def _normalize(text: str) -> str:
    normalized = text.lower()
    for pattern, concept in CONCEPTS.items():
        normalized = re.sub(pattern, concept, normalized)
    return normalized


class PolicyIndex:
    """Index fictional documents with no downloads or credentials in demo mode."""

    def __init__(self, directory: Path | str = DEFAULT_KNOWLEDGE_DIR, *, live: bool = False):
        self.chunks = load_policy_chunks(directory)
        self.topics = sorted({chunk.topic for chunk in self.chunks})
        self.client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        self.live = live
        self._lock = Lock()
        self._provider = None
        self._provider_collection = None
        self._local_vectorizer = TfidfVectorizer(
            preprocessor=_normalize, stop_words=STOP_WORDS,
            ngram_range=(1, 2), sublinear_tf=True,
        )
        docs = [f"{chunk.section} {chunk.section} {chunk.title} {chunk.text}" for chunk in self.chunks]
        vectors = self._local_vectorizer.fit_transform(docs).toarray().tolist()
        self._local_collection = self._populate(LOCAL_MODE, vectors)

    def _collection(self, embedding_id: str):
        corpus = "\n".join(f"{c.chunk_id}{c.title}{c.text}" for c in self.chunks)
        fingerprint = hashlib.sha256(f"{embedding_id}\n{corpus}".encode()).hexdigest()[:24]
        return self.client.get_or_create_collection(
            name=f"academic-policies-{fingerprint}",
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    def _populate(self, embedding_id: str, vectors: list[list[float]]):
        collection = self._collection(embedding_id)
        if collection.count() == len(self.chunks):
            return collection
        collection.upsert(
            ids=[chunk.chunk_id for chunk in self.chunks],
            embeddings=vectors,
            documents=[chunk.text for chunk in self.chunks],
            metadatas=[
                {"topic": chunk.topic, "title": chunk.title, "section": chunk.section}
                for chunk in self.chunks
            ],
        )
        return collection

    def _provider_resources(self):
        # A custom chat provider may have no embedding endpoint. Embeddings are opt-in.
        model = os.getenv("OPENAI_EMBEDDING_MODEL")
        key = os.getenv("OPENAI_API_KEY")
        if not (self.live and model and key):
            return None, None
        with self._lock:
            if self._provider is None:
                from langchain_openai import OpenAIEmbeddings

                base_url = os.getenv("OPENAI_BASE_URL") or None
                provider = OpenAIEmbeddings(
                    model=model, api_key=key, base_url=base_url, request_timeout=8,
                    max_retries=0, check_embedding_ctx_length=False,
                )
                embedding_id = f"{base_url}:{model}"
                collection = self._collection(embedding_id)
                if collection.count() != len(self.chunks):
                    vectors = provider.embed_documents([
                        f"{chunk.title} / {chunk.section}\n{chunk.text}" for chunk in self.chunks
                    ])
                    collection = self._populate(embedding_id, vectors)
                self._provider, self._provider_collection = provider, collection
            return self._provider, self._provider_collection

    def _search(self, collection, vector, k, topic, minimum_score, mode) -> list[PolicyHit]:
        size = sum(1 for chunk in self.chunks if topic is None or chunk.topic == topic)
        results = collection.query(
            query_embeddings=[vector], n_results=min(k, size),
            where={"topic": topic} if topic else None,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for chunk_id, text, meta, distance in zip(
            results["ids"][0], results["documents"][0], results["metadatas"][0],
            results["distances"][0], strict=True,
        ):
            score = min(max(1 - distance, 0.0), 1.0)
            if score >= minimum_score:
                hits.append(PolicyHit(
                    chunk_id=chunk_id, topic=meta["topic"], title=meta["title"],
                    section=meta["section"], text=text, score=score, retrieval_mode=mode,
                ))
        return hits

    def search(self, query: str, k: int = 3, topic: str | None = None) -> list[PolicyHit]:
        if not 1 <= k <= 10:
            raise ValueError("Policy search returns between 1 and 10 sections")
        if topic is not None and topic not in self.topics:
            raise ValueError("Unknown policy topic")
        query = query.strip()[:500]
        if not query:
            return []
        try:
            provider, collection = self._provider_resources()
            if provider is not None:
                return self._search(
                    collection, provider.embed_query(query), k, topic, PROVIDER_MIN_SIMILARITY,
                    PROVIDER_MODE,
                )
        except Exception:
            # Provider outages leave the local corpus and retrieval available.
            pass
        vector = self._local_vectorizer.transform([query])
        if not vector.nnz:
            return []
        return self._search(
            self._local_collection, vector.toarray()[0].tolist(), k, topic,
            LOCAL_MIN_SIMILARITY, LOCAL_MODE,
        )
