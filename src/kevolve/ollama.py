"""Optional local model requests. No network access unless explicitly enabled."""

from dataclasses import dataclass
from http.client import HTTPConnection
import json


def _generate(model: str, prompt: str, field: str, schema: dict) -> object:
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
        "format": {
            "type": "object",
            "properties": {field: schema},
            "required": [field],
            "additionalProperties": False,
        },
    })
    connection = HTTPConnection("127.0.0.1", 11434, timeout=60)
    try:
        connection.request("POST", "/api/generate", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Ollama returned HTTP {response.status}")
        reply = json.loads(response.read(65536))
    finally:
        connection.close()
    selection = json.loads(reply["response"])
    if not isinstance(selection, dict) or set(selection) != {field}:
        raise ValueError(f"expected a single {field} from Ollama")
    return selection[field]


@dataclass(frozen=True)
class OllamaSelector:
    model: str

    def __call__(self, prompt: str, count: int) -> int:
        choice = _generate(self.model, prompt, "choice", {"type": "integer", "enum": list(range(count))})
        if type(choice) is not int or not 0 <= choice < count:
            raise ValueError("invalid choice")
        return choice


@dataclass(frozen=True)
class OllamaEditor:
    model: str

    def __call__(self, prompt: str) -> str:
        # Constrain decoding to a balanced sum. The generator still validates
        # the full statement and every index before rendering device code.
        pair = r"\(sums\[[0-3]\] \+ sums\[[0-3]\]\)"
        statement = _generate(self.model, prompt, "statement", {
            "type": "string", "pattern": rf"^float sum = {pair} \+ {pair};$",
        })
        if not isinstance(statement, str):
            raise ValueError("expected a CUDA statement")
        return statement
