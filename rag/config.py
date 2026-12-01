"""Default settings. Abstention thresholds depend on the embedding model's score scale."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
EVAL_FILE = ROOT / "eval" / "questions.jsonl"

DEFAULT_EMBEDDER = "minilm"
DEFAULT_RETRIEVER = "dense"  # best on the eval set; "hybrid" and "bm25" are also available
TOP_K = 4
# Cosine-similarity floor below which the engine refuses to answer.
MIN_SCORE = {"minilm": 0.35, "tfidf": 0.12}
