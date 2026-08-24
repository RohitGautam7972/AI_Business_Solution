"""
In-Memory Vector Store for RAG Knowledge Objects.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from app.rag.embeddings import SimpleEmbeddingProvider, cosine_similarity


class VectorStoreItem:
    def __init__(self, item_id: str, content: str, metadata: Dict[str, Any], raw_object: Dict[str, Any]):
        self.item_id = item_id
        self.content = content
        self.metadata = metadata
        self.raw_object = raw_object
        self.embedding: Dict[str, float] = {}


class InMemoryVectorStore:
    def __init__(self):
        self.items: List[VectorStoreItem] = []
        self.embedder = SimpleEmbeddingProvider()

    def add_document(self, item_id: str, content: str, metadata: Dict[str, Any], raw_object: Dict[str, Any]) -> None:
        item = VectorStoreItem(item_id, content, metadata, raw_object)
        item.embedding = self.embedder.embed_text(content)
        self.items.append(item)

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.20,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        query_vec = self.embedder.embed_text(query)
        if not query_vec:
            return []

        from app.rag.embeddings import tokenize
        query_terms = tokenize(query, remove_stopwords=True)
        if not query_terms:
            return []

        results = []

        for item in self.items:
            # Metadata filter check
            if filter_metadata:
                match = True
                for key, val in filter_metadata.items():
                    item_val = item.metadata.get(key)
                    if isinstance(item_val, list):
                        if val not in item_val:
                            match = False
                            break
                    elif item_val != val:
                        match = False
                        break
                if not match:
                    continue

            score = cosine_similarity(query_vec, item.embedding)
            
            # Direct keyword match boost if meaningful query term appears directly in content
            content_lower = item.content.lower()
            direct_hits = sum(1 for t in query_terms if t in content_lower)
            if direct_hits > 0:
                score += 0.10 * min(direct_hits, 2)

            if score >= min_score:
                results.append({
                    "score": round(score, 4),
                    "item_id": item.item_id,
                    "content": item.content,
                    "metadata": item.metadata,
                    "raw_object": item.raw_object,
                })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

