"""
AI Solution Catalog Retriever (Knowledge Type 2).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.rag.retriever import BaseRetriever
from app.rag.vector_store import InMemoryVectorStore


class AISolutionRetriever(BaseRetriever):


    def __init__(self, json_path: Optional[Path] = None):
        if json_path is None:
            json_path = Path(__file__).resolve().parent.parent / "knowledge" / "ai_solutions.json"

        self.store = InMemoryVectorStore()
        self._load_solutions(json_path)

    def _load_solutions(self, path: Path) -> None:
        if not path.exists():
            print(f"[RAG WARNING]: {path} not found.")
            return

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for entry in data:
                content_text = (
                    f"{entry.get('solution_name', '')} "
                    f"{' '.join(entry.get('problem', []))} "
                    f"{' '.join(entry.get('use_cases', []))} "
                    f"{' '.join(entry.get('how_it_works', []))} "
                    f"{' '.join(entry.get('best_for', []))} "
                    f"{entry.get('category', '')}"
                )

                metadata = {
                    "solution_id": entry.get("solution_id"),
                    "category": entry.get("category"),
                    "best_for": entry.get("best_for", []),
                    "complexity": entry.get("complexity"),
                }

                self.store.add_document(
                    item_id=entry.get("solution_id"),
                    content=content_text,
                    metadata=metadata,
                    raw_object=entry,
                )
        except Exception as err:
            print(f"[RAG ERROR]: Failed to load ai_solutions.json: {err}")

    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        industry = kwargs.get("industry")
        filter_metadata = {"best_for": industry} if industry else None

        # Primary search with industry filter
        results = self.store.search(query=query, top_k=top_k, min_score=0.01, filter_metadata=filter_metadata)

        # Fallback to unfiltered search if filtered returns fewer items
        if len(results) < top_k:
            unfiltered = self.store.search(query=query, top_k=top_k, min_score=0.01)
            existing_ids = {r["item_id"] for r in results}
            for item in unfiltered:
                if item["item_id"] not in existing_ids:
                    results.append(item)
                if len(results) >= top_k:
                    break

        return results

    def get_by_id(self, solution_id: str) -> Optional[Dict[str, Any]]:
        """Exact lookup by solution_id, so a follow-up like 'how would it work?'
        can re-open the solution just discussed instead of re-running search."""
        if not solution_id:
            return None
        for item in self.store.items:
            if item.item_id == solution_id:
                return item.raw_object
        return None


_solution_retriever_instance: Optional[AISolutionRetriever] = None


def get_ai_solution_retriever() -> AISolutionRetriever:
    global _solution_retriever_instance
    if _solution_retriever_instance is None:
        _solution_retriever_instance = AISolutionRetriever()
    return _solution_retriever_instance