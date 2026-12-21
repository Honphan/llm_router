"""HTTP client of the Router API used by the Streamlit pages (the UI never touches the core)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import httpx


class ApiError(RuntimeError):
    """The API answered with an error status; ``detail`` is its JSON ``detail`` when present."""

    def __init__(self, status: int, detail: Any) -> None:
        self.status = status
        self.detail = detail
        super().__init__(f"HTTP {status}: {detail}")

    def messages(self) -> list[str]:
        """The error as a list of lines for display."""
        detail = self.detail
        if isinstance(detail, dict):
            lines = list(detail.get("errors") or [])
            return lines or [str(detail)]
        if isinstance(detail, list):  # FastAPI validation errors
            return [
                str(item.get("msg", item)) if isinstance(item, dict) else str(item)
                for item in detail
            ]
        return [str(detail)]


class ApiClient:
    def __init__(
        self,
        base_url: str,
        timeout_s: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport
        )

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            raise ApiError(0, f"không kết nối được Router API ({type(error).__name__})") from error
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiError(response.status_code, detail)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    # status and tiers
    def status(self) -> dict[str, Any]:
        return self._call("GET", "/api/status")

    def tier_lookup(self, name: str) -> dict[str, Any]:
        return self._call("GET", "/api/tiers/lookup", params={"name": name})

    def tier_names(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        return self._call("GET", "/api/tiers/names", params={"q": query, "limit": limit})["names"]

    # model library
    def list_models(self) -> list[dict[str, Any]]:
        return self._call("GET", "/api/models")

    def add_model(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/api/models", json=dict(payload))

    def update_model(self, model_id: int, changes: Mapping[str, Any]) -> dict[str, Any]:
        return self._call("PUT", f"/api/models/{model_id}", json=dict(changes))

    def delete_model(self, model_id: int) -> None:
        self._call("DELETE", f"/api/models/{model_id}")

    def test_model(self, model_id: int) -> dict[str, Any]:
        return self._call("POST", f"/api/models/{model_id}/test")

    # role configuration
    def get_config(self) -> dict[str, Any]:
        return self._call("GET", "/api/config")

    def check_config(self, config: Mapping[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/api/config/check", json=dict(config))

    def put_config(self, config: Mapping[str, Any]) -> dict[str, Any]:
        return self._call("PUT", "/api/config", json=dict(config))

    def suggest_config(self) -> dict[str, Any]:
        return self._call("POST", "/api/config/suggest")

    # chat, feedback, statistics
    def chat(self, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        body = {"model": "router", "messages": [dict(m) for m in messages]}
        return self._call("POST", "/v1/chat/completions", json=body)

    def feedback(self, request_id: int, thumbs: int) -> dict[str, Any]:
        return self._call(
            "POST", "/api/feedback", json={"request_id": request_id, "thumbs": thumbs}
        )

    def stats(self, recent: int = 20) -> dict[str, Any]:
        return self._call("GET", "/api/stats", params={"recent": recent})
