"""Tests for increment_usage in DynamoStateStore."""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

from state.dynamo import DynamoStateStore


class TestIncrementUsage:
    def test_increments_counters(self):
        mock_table = MagicMock()
        store = DynamoStateStore(table=mock_table)

        store.increment_usage(
            workspace_id="W1",
            user_id="U1",
            turns=1,
            output_tokens=500,
            tool_calls=2,
            estimated_cost=0.01,
        )

        daily, monthly = (c[1] for c in mock_table.update_item.call_args_list)
        assert daily["Key"]["pk"] == monthly["Key"]["pk"] == "WORKSPACE#W1"
        assert "USAGE#U1#" in daily["Key"]["sk"]
        assert monthly["Key"]["sk"] == f"USAGE#{date.today():%Y-%m}"
        assert ":t" in daily["ExpressionAttributeValues"]

    def test_default_zero_increments(self):
        mock_table = MagicMock()
        store = DynamoStateStore(table=mock_table)

        store.increment_usage(workspace_id="W1", user_id="U1")

        assert mock_table.update_item.call_count == 2
