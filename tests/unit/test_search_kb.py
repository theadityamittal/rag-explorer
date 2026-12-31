"""Tests for search_kb agent tool, with the real scoring behind it."""

from __future__ import annotations

from unittest.mock import MagicMock

from agent.tools.search_kb import SearchKBTool
from rag.pipeline import RAGPipeline
from rag.vectorstore import SearchResult


def _tool(hits=(), error=None, min_confidence=0.3) -> tuple[SearchKBTool, MagicMock]:
    vectorstore = MagicMock()
    vectorstore.search.return_value = list(hits)
    vectorstore.search.side_effect = error
    pipeline = RAGPipeline(vectorstore=vectorstore, storage=MagicMock())
    tool = SearchKBTool(
        pipeline=pipeline, workspace_id="W1", min_confidence=min_confidence
    )
    return tool, vectorstore


class TestSearchKBTool:
    def test_name(self):
        assert _tool()[0].name == "search_kb"

    def test_returns_text_and_where_it_came_from(self):
        tool, vectorstore = _tool(
            [
                SearchResult(
                    id="1",
                    score=0.85,
                    text="The events team meets on Mondays.",
                    metadata={"source_url": "https://example.org/events"},
                )
            ]
        )

        result = tool.execute(query="events team")

        assert result.ok is True
        assert result.data["answer_found"] is True
        assert result.data["results"] == [
            {
                "text": "The events team meets on Mondays.",
                "source_url": "https://example.org/events",
            }
        ]
        assert vectorstore.search.call_args.kwargs["namespace"] == "W1"

    def test_no_results_means_no_answer(self):
        result = _tool()[0].execute(query="nonexistent topic")

        assert result.ok is True
        assert result.data["answer_found"] is False

    def test_weak_matches_are_held_back(self):
        """Below the mark the model sees no text, so it can't build a guess on it."""
        weak = [SearchResult(id="1", score=0.1, text="Donate today")]
        tool, _ = _tool(weak, min_confidence=0.3)

        result = tool.execute(query="parking permits")

        assert result.data["answer_found"] is False
        assert result.data["results"] == []

    def test_search_handles_error(self):
        result = _tool(error=Exception("Pinecone timeout"))[0].execute(query="x")

        assert result.ok is False
        assert "Pinecone timeout" in result.error
