"""A local stand-in for the OpenAI Chat Completions endpoint.

It enforces the request rules of ``gpt-6-luna`` (a reasoning model) so the
real client code path -- the official ``openai`` SDK, HTTP, error handling --
can be tested without an API key or cost:

* ``max_tokens`` is rejected (``max_completion_tokens`` is required);
* ``temperature`` is rejected unless ``reasoning_effort == "none"``;
* an unknown model returns 404, a wrong key returns 401.

Extra strictness switches simulate other API behaviour (rejecting
``temperature`` / ``seed`` / ``response_format`` outright, or returning an empty
answer when the token budget is small).
"""
from __future__ import annotations

import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ASPECTS = ["revenue", "growth", "profitability", "management", "guidance", "risk"]
VALID_KEY = "sk-test-key"
VALID_MODELS = {"gpt-6-luna"}


class FakeOpenAI:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.reject_temperature_always = False
        self.reject_seed = False
        self.reject_response_format = False
        self.empty_if_budget_below: int | None = None
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def start(self) -> "FakeOpenAI":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    # ------------------------------------------------------------------ #
    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence test output
                pass

            def _send(self, status: int, payload: dict) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _error(self, status: int, message: str, param: str | None = None,
                       etype: str = "invalid_request_error", code: str | None = None) -> None:
                self._send(status, {"error": {"message": message, "type": etype,
                                              "param": param, "code": code}})

            def do_POST(self):  # noqa: N802 (http.server API)
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length) or b"{}")
                fake.requests.append(req)

                if self.headers.get("Authorization") != f"Bearer {VALID_KEY}":
                    return self._error(401, "Incorrect API key provided.", etype="invalid_request_error",
                                       code="invalid_api_key")
                if not self.path.endswith("/chat/completions"):
                    return self._error(404, "Not found")
                if req.get("model") not in VALID_MODELS:
                    return self._error(404, f"The model `{req.get('model')}` does not exist "
                                            "or you do not have access to it.", code="model_not_found")
                if "max_tokens" in req:
                    return self._error(400, "Unsupported parameter: 'max_tokens' is not supported with "
                                            "this model. Use 'max_completion_tokens' instead.", "max_tokens",
                                       code="unsupported_parameter")
                effort = req.get("reasoning_effort", "medium")
                if "temperature" in req and (fake.reject_temperature_always or effort != "none"):
                    return self._error(400, f"Unsupported value: 'temperature' does not support "
                                            f"{req['temperature']} with this model.", "temperature",
                                       code="unsupported_value")
                if fake.reject_seed and "seed" in req:
                    return self._error(400, "Unsupported parameter: 'seed' is not supported with this model.",
                                       "seed", code="unsupported_parameter")
                if fake.reject_response_format and "response_format" in req:
                    return self._error(400, "Unsupported parameter: 'response_format' is not supported "
                                            "with this model.", "response_format", code="unsupported_parameter")

                budget = req.get("max_completion_tokens", 10**9)
                if fake.empty_if_budget_below is not None and budget < fake.empty_if_budget_below:
                    return self._send(200, _completion(req, "", finish_reason="length"))

                user = req["messages"][-1]["content"]
                rng = random.Random(len(user))
                scores = {a: round(rng.uniform(-1, 1), 3) for a in ASPECTS}
                if '"article"' in user:  # generation request
                    words = " ".join(["Revenue growth margins guidance management risk."] * 12)
                    content = json.dumps({"article": f"Quarter {len(fake.requests)}. {words}", **scores})
                else:  # scoring request
                    content = json.dumps(scores)
                return self._send(200, _completion(req, content))

        return Handler


def _completion(req: dict, content: str, finish_reason: str = "stop") -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": req.get("model"),
        "choices": [{"index": 0, "finish_reason": finish_reason,
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }
