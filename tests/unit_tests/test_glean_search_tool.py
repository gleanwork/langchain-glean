import asyncio
import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from langchain_glean.retrievers import GleanSearchRetriever
from langchain_glean.retrievers.search import SearchBasicRequest
from langchain_glean.tools.search import GleanSearchTool


class TestGleanSearchToolDataSources:
    """Regression tests for https://github.com/gleanwork/langchain-glean/issues/26.

    ``GleanSearchTool.args_schema`` is ``SearchBasicRequest``, which exposes both
    ``query`` and ``data_sources``. LangChain unpacks the validated schema fields
    as separate kwargs when calling ``_run``/``_arun``, so both methods must
    accept ``data_sources`` — previously they only accepted ``query`` and any
    LLM tool call that included ``data_sources`` crashed with::

        TypeError: GleanSearchTool._arun() got an unexpected keyword argument 'data_sources'
    """

    @pytest.fixture(autouse=True)
    def setup_method(self):  # noqa: ANN201
        """Set up the tool with the Glean SDK mocked at the module boundary."""
        os.environ["GLEAN_INSTANCE"] = "test-glean"
        os.environ["GLEAN_API_TOKEN"] = "test-token"
        os.environ["GLEAN_ACT_AS"] = "test@example.com"

        # Mock the Glean class where it's directly used (same boundary as the
        # retriever unit tests).
        self.mock_glean_patcher = patch("langchain_glean._api_client_mixin.Glean")
        self.mock_glean = self.mock_glean_patcher.start()

        mock_client = MagicMock()
        self.mock_glean.return_value.__enter__.return_value.client = mock_client
        self.mock_search = MagicMock()
        mock_client.search = self.mock_search

        mock_document = SimpleNamespace(
            id="doc-123",
            datasource="slack",
            doc_type="Message",
            title="Sample Document",
            url="https://example.com/doc",
            metadata=None,
        )
        mock_result = SimpleNamespace(
            tracking_token="sample-token",
            document=mock_document,
            title="Sample Document",
            url="https://example.com/doc",
            snippets=[SimpleNamespace(text="This is a sample snippet.", ranges=[])],
            clustered_results=None,
        )
        mock_response = MagicMock()
        mock_response.results = [mock_result]

        self.mock_search.query = MagicMock(return_value=mock_response)
        self.mock_search.query_async = AsyncMock(return_value=mock_response)

        self.tool = GleanSearchTool(retriever=GleanSearchRetriever())

        yield

        self.mock_glean_patcher.stop()
        for var in ["GLEAN_INSTANCE", "GLEAN_API_TOKEN", "GLEAN_ACT_AS"]:
            os.environ.pop(var, None)

    def _assert_datasource_facet(self, call_kwargs: dict[str, Any]) -> None:
        """The retriever turns data_sources into a datasource facet filter."""
        request_options = call_kwargs["request_options"]
        facet = request_options.facet_filters[0]
        assert facet.field_name == "datasource"
        assert [v.value for v in facet.values] == ["slack"]

    def test_run_accepts_data_sources_kwarg(self) -> None:
        """_run must not raise TypeError when LangChain passes data_sources."""
        result = self.tool._run(query="quarterly report", data_sources=["slack"])

        assert "Sample Document" in result
        self._assert_datasource_facet(self.mock_search.query.call_args.kwargs)

    def test_arun_accepts_data_sources_kwarg(self) -> None:
        """_arun must not raise TypeError when LangChain passes data_sources."""
        result = asyncio.run(self.tool._arun(query="quarterly report", data_sources=["slack"]))

        assert "Sample Document" in result
        self._assert_datasource_facet(self.mock_search.query_async.call_args.kwargs)

    def test_invoke_with_data_sources(self) -> None:
        """End-to-end LangChain path: invoke() with both schema fields set."""
        result = self.tool.invoke({"query": "quarterly report", "data_sources": ["slack"]})

        assert "Sample Document" in result
        self._assert_datasource_facet(self.mock_search.query.call_args.kwargs)

    def test_run_with_dict_input_data_sources(self) -> None:
        """A dict input carrying a data_sources key is routed into the request."""
        result = self.tool._run(query={"query": "quarterly report", "data_sources": ["slack"]})

        assert "Sample Document" in result
        self._assert_datasource_facet(self.mock_search.query.call_args.kwargs)

    def test_run_request_object_data_sources_override(self) -> None:
        """An explicit data_sources parameter overrides the request object's."""
        request = SearchBasicRequest(query="quarterly report", data_sources=["gdrive"])

        result = self.tool._run(query=request, data_sources=["slack"])

        assert "Sample Document" in result
        self._assert_datasource_facet(self.mock_search.query.call_args.kwargs)

    def test_run_without_data_sources_unchanged(self) -> None:
        """Plain query calls behave exactly as before (no facet filter sent)."""
        result = self.tool._run(query="quarterly report")

        assert "Sample Document" in result
        assert self.mock_search.query.call_args.kwargs.get("request_options") is None
