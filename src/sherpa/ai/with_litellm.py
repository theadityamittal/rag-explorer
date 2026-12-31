"""Any of the hundred or so services that LiteLLM knows. An optional extra.

It isn't part of the normal install: it brings about sixty packages, and copies of it
with stolen-credential malware were published twice in 2026. Install the exact files
that were checked, from ``requirements/litellm.txt``, not the newest version.
"""

from __future__ import annotations

import os
from typing import Any

from sherpa.ai.model import AIError, Reply, for_model
from sherpa.ai.openai_format import read_response


class WithLiteLLM:
    def __init__(
        self,
        *,
        name: str,
        model: str,
        api_key: str,
        base_url: str | None,
        timeout: float,
        think: str = "",
    ) -> None:
        # Use the price list it came with instead of fetching one at every start
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        try:
            import litellm  # type: ignore[import-not-found,unused-ignore]
        except ImportError as e:
            raise AIError(
                "LiteLLM isn't installed. Run: "
                "pip install --require-hashes -r requirements/litellm.txt"
            ) from e
        litellm.telemetry = False
        litellm.suppress_debug_info = True
        self.name = name
        self._completion = litellm.completion
        self._options: dict[str, Any] = {
            "model": model,
            "api_key": api_key or None,
            "api_base": base_url,
            "timeout": timeout,
            "num_retries": 2,
        }
        if think:
            self._options["reasoning_effort"] = think

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        options = {**self._options, **({"tools": tools} if tools else {})}
        response = self._completion(messages=for_model(messages, self.name), **options)
        return read_response(response, self.name)
