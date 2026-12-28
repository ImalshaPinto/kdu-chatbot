"""Check that Ollama is reachable and the configured models are available."""

import json
from urllib.error import URLError
from urllib.request import urlopen

from src.config import OLLAMA_HOST, REQUIRED_MODELS


def main() -> int:
    """Print Ollama status and return a process status code."""
    try:
        with urlopen(f"{OLLAMA_HOST}/api/tags", timeout=3) as response:
            available_models = {
                model["name"] for model in json.load(response).get("models", [])
            }
    except (OSError, URLError, TimeoutError) as error:
        print(f"Ollama is not reachable at {OLLAMA_HOST}: {error}")
        print("Start Ollama, then run this check again.")
        return 1

    missing_models = [model for model in REQUIRED_MODELS if model not in available_models]
    if missing_models:
        print("Ollama is running, but these required models are missing:")
        for model in missing_models:
            print(f"  - {model}")
        print("Pull each model with: ollama pull <model>")
        return 1

    print("Ollama is running and all configured models are available:")
    for model in REQUIRED_MODELS:
        print(f"  - {model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())