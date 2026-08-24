"""
Audit Guidance Knowledge Base Retriever (Knowledge Type 1).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.rag.retriever import BaseRetriever
from app.rag.vector_store import InMemoryVectorStore


class AuditGuidanceRetriever(BaseRetriever):
    def __init__(self, json_path: Optional[Path] = None):
        if json_path is None:
            json_path = Path(__file__).resolve().parent.parent / "knowledge" / "audit_guidance.json"
            
        self.store = InMemoryVectorStore()
        self._load_knowledge(json_path)

    def _load_knowledge(self, path: Path) -> None:
        if not path.exists():
            print(f"[RAG WARNING]: {path} not found.")
            return

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for entry in data:
                # Combine search text fields for vector representation
                content_text = f"{entry.get('field', '')} {entry.get('question', '')} {entry.get('definition', '')} " \
                               f"{' '.join(entry.get('examples', []))} {entry.get('why_we_ask', '')}"
                
                metadata = {
                    "field": entry.get("field"),
                    "knowledge_type": entry.get("knowledge_type"),
                }
                
                self.store.add_document(
                    item_id=entry.get("id", f"GUIDE_{entry.get('field')}"),
                    content=content_text,
                    metadata=metadata,
                    raw_object=entry,
                )
        except Exception as err:
            print(f"[RAG ERROR]: Failed to load audit_guidance.json: {err}")

    def retrieve(self, query: str, top_k: int = 3, **kwargs) -> List[Dict[str, Any]]:
        field_filter = kwargs.get("field")
        filter_metadata = {"field": field_filter} if field_filter else None
        return self.store.search(query=query, top_k=top_k, min_score=0.01, filter_metadata=filter_metadata)

    def get_by_field(self, field_name: str) -> Optional[Dict[str, Any]]:
        """Exact lookup by form field name."""
        for item in self.store.items:
            if item.metadata.get("field") == field_name.strip().lower():
                return item.raw_object
        return None


# Global singleton instance
_audit_retriever_instance: Optional[AuditGuidanceRetriever] = None


def get_audit_guidance_retriever() -> AuditGuidanceRetriever:
    global _audit_retriever_instance
    if _audit_retriever_instance is None:
        _audit_retriever_instance = AuditGuidanceRetriever()
    return _audit_retriever_instance
