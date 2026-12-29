"""Optional local model selector. No network access unless explicitly enabled."""

from dataclasses import dataclass
from http.client import HTTPConnection
import json


@dataclass(frozen=True)
class OllamaSelector:
    model: str

    def __call__(self, prompt: str, count: int) -> int:
        body = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
            "format": {
                "type": "object",
                "properties": {"choice": {"type": "integer", "enum": list(range(count))}},
                "required": ["choice"],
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
        if not isinstance(selection, dict) or set(selection) != {"choice"}:
            raise ValueError("expected a single choice from Ollama")
        return selection["choice"]
