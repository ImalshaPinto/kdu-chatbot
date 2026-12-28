"""Central project paths and model settings."""

from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
INDEX_DIR = DATA_DIR / "index"
ONTOLOGY_DIR = PROJECT_ROOT / "ontology"
EVAL_DIR = PROJECT_ROOT / "eval"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
GENERATION_MODEL = os.environ.get("OLLAMA_GENERATION_MODEL", "llama3.2:latest")
EMBEDDING_MODEL = os.environ.get("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest")
AVAILABLE_GENERATION_MODELS = (GENERATION_MODEL, "gemma3:12b")
REQUIRED_MODELS = (GENERATION_MODEL, EMBEDDING_MODEL)

TOP_K = 5
SIMILARITY_THRESHOLD: float | None = 0.58
SAFETY_SIMILARITY_THRESHOLD = 0.68
CHUNK_TARGET_WORDS = 250
CHUNK_MAX_WORDS = 300
CHUNK_OVERLAP_WORDS = 40
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"
CHUNKS_PATH = INDEX_DIR / "chunks.json"