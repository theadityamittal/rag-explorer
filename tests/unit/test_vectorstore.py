"""Tests for Pinecone vectorstore client."""

from unittest.mock import MagicMock, patch

import pytest

from rag.vectorstore import PineconeVectorStore, SearchResult


class TestPineconeVectorStore:
    @patch("rag.vectorstore.Pinecone")
    def test_upsert_chunks(self, mock_pinecone_cls):
        mock_index = MagicMock()
        mock_pinecone_cls.return_value.Index.return_value = mock_index

        store = PineconeVectorStore(api_key="test-key", index_name="test-index")
        store.upsert(
            texts=["Hello world", "Goodbye"],
            ids=["id1", "id2"],
            namespace="workspace-1",
            metadata_list=[
                {"source_url": "https://example.com"},
                {"source_url": "https://example.com/bye"},
            ],
        )

        mock_index.upsert_records.assert_called_once()

    @patch("rag.vectorstore.Pinecone")
    def test_search_returns_results(self, mock_pinecone_cls):
        mock_index = MagicMock()
        mock_pinecone_cls.return_value.Index.return_value = mock_index
        mock_index.search.return_value = {
            "result": {
                "hits": [
                    {
                        "_id": "id1",
                        "_score": 0.92,
                        "fields": {
                            "chunk_text": "Refund policy...",
                            "source_url": "https://example.com",
                            "category": "policy",
                        },
                    },
                ]
            }
        }

        store = PineconeVectorStore(api_key="test-key", index_name="test-index")
        results = store.search(
            query="refund policy",
            namespace="workspace-1",
            top_k=5,
        )

        assert len(results) == 1
        assert isinstance(results[0], SearchResult)
        assert results[0].id == "id1"
        assert results[0].score == 0.92
        assert results[0].text == "Refund policy..."
        assert results[0].metadata["source_url"] == "https://example.com"

    @patch("rag.vectorstore.Pinecone")
    def test_search_with_metadata_filter(self, mock_pinecone_cls):
        mock_index = MagicMock()
        mock_pinecone_cls.return_value.Index.return_value = mock_index
        mock_index.search.return_value = {"result": {"hits": []}}

        store = PineconeVectorStore(api_key="test-key", index_name="test-index")
        store.search(
            query="events",
            namespace="workspace-1",
            top_k=3,
            filter_metadata={"category": "events"},
        )

        call_kwargs = mock_index.search.call_args[1]
        assert "filter" in call_kwargs

    @patch("rag.vectorstore.Pinecone")
    def test_search_empty_results(self, mock_pinecone_cls):
        mock_index = MagicMock()
        mock_pinecone_cls.return_value.Index.return_value = mock_index
        mock_index.search.return_value = {"result": {"hits": []}}

        store = PineconeVectorStore(api_key="test-key", index_name="test-index")
        results = store.search(query="nonexistent", namespace="ws-1", top_k=5)
        assert results == []

    @patch("rag.vectorstore.Pinecone")
    def test_delete_namespace(self, mock_pinecone_cls):
        mock_index = MagicMock()
        mock_pinecone_cls.return_value.Index.return_value = mock_index

        store = PineconeVectorStore(api_key="test-key", index_name="test-index")
        store.delete_namespace(namespace="workspace-1")
        mock_index.delete.assert_called_once_with(
            delete_all=True, namespace="workspace-1"
        )

    def test_search_result_is_frozen(self):
        result = SearchResult(id="id1", score=0.9, text="hello", metadata={})
        with pytest.raises(AttributeError):
            result.score = 0.5


class TestRealClientShapes:
    """The mocks above return dicts; the installed client returns its own objects."""

    @patch("rag.vectorstore.Pinecone")
    def test_search_reads_the_installed_clients_hits(self, mock_pinecone_cls):
        import msgspec
        from pinecone.models.vectors.search import SearchRecordsResponse

        wire = (
            b'{"result": {"hits": [{"_id": "id1", "_score": 0.5, "fields": '
            b'{"chunk_text": "Hi", "source_url": "https://e.org"}}]}, '
            b'"usage": {"read_units": 1}}'
        )
        mock_pinecone_cls.return_value.Index.return_value.search.return_value = (
            msgspec.json.decode(wire, type=SearchRecordsResponse)
        )

        store = PineconeVectorStore(api_key="k", index_name="i")
        results = store.search(query="q", namespace="W1")

        assert [(r.id, r.score, r.text) for r in results] == [("id1", 0.5, "Hi")]
        assert results[0].metadata == {"source_url": "https://e.org"}

    @patch("rag.vectorstore.Pinecone")
    def test_upsert_splits_long_pages_into_batches(self, mock_pinecone_cls):
        index = mock_pinecone_cls.return_value.Index.return_value
        store = PineconeVectorStore(api_key="k", index_name="i")

        store.upsert(
            texts=[f"t{i}" for i in range(200)],
            ids=[f"id{i}" for i in range(200)],
            namespace="W1",
        )

        sizes = [len(c.kwargs["records"]) for c in index.upsert_records.call_args_list]
        assert sizes == [96, 96, 8]
