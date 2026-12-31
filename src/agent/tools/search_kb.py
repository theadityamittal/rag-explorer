"""search_kb tool — looks things up in the organization's website."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from agent.tools.base import AgentTool, ToolResult

if TYPE_CHECKING:
    from rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)


class SearchKBTool(AgentTool):
    """Search the pages saved during setup, and hold back weak matches.

    A result below ``min_confidence`` returns no text at all, so the model has
    nothing to build a guess on and has to say it doesn't know.
    """

    def __init__(
        self, *, pipeline: RAGPipeline, workspace_id: str, min_confidence: float
    ) -> None:
        self._pipeline = pipeline
        self._workspace_id = workspace_id
        self._min_confidence = min_confidence

    @property
    def name(self) -> str:
        return "search_kb"

    @property
    def description(self) -> str:
        return "Search the organization's knowledge base for relevant information."

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query",
                }
            },
            "required": ["query"],
        }

    def execute(self, **kwargs: Any) -> ToolResult:
        query = kwargs.get("query", "")
        try:
            found = self._pipeline.query(
                query=query, workspace_id=self._workspace_id, top_k=5
            )
        except Exception as e:
            logger.exception("search_kb failed for query: %s", query)
            return ToolResult.failure(error=f"Knowledge base search failed: {e}")

        score = found.confidence.score
        if score < self._min_confidence:
            logger.info("search_kb: confidence %.2f is too low", score)
            return ToolResult.success(
                data={
                    "answer_found": False,
                    "confidence": score,
                    "results": [],
                    "note": "Nothing on the website answers this. Say you don't know.",
                }
            )
        return ToolResult.success(
            data={
                "answer_found": True,
                "confidence": score,
                "results": [
                    {"text": r.text, "source_url": r.metadata.get("source_url", "")}
                    for r in found.results
                ],
            }
        )
