from pathlib import Path


ROOT = Path(__file__).resolve().parent

KB_DIR = ROOT / "knowledge_base"

CACHE_DIR = ROOT / ".cache" / "embeddings"

PROMPT_DIR = ROOT / "prompts"

RAG_PROMPT = "v9_rag.md"

CURRENT_MAIN_PROMPT = "v8_decomposition.md"

EVALUATION_DIR = ROOT / "evaluation"

BENCHMARK_DIR = EVALUATION_DIR / "benchmark"