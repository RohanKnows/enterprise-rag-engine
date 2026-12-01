"""Command line: `python -m rag.cli ask "question"` or `python -m rag.cli eval`."""

from __future__ import annotations

import argparse
import json

from . import config
from .chunking import load_corpus
from .embeddings import get_embedder
from .evaluate import load_questions, run, to_markdown
from .generator import get_generator
from .pipeline import RAGPipeline
from .retriever import build_retriever


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="answer a question")
    ask.add_argument("question")
    ask.add_argument("--generator", default="extractive", choices=["extractive", "ollama", "openai"])
    ev = sub.add_parser("eval", help="evaluate retrieval and abstention")
    ev.add_argument("--out", default=None, help="write markdown results to this file")
    for s in (ask, ev):
        s.add_argument("--embedder", default=config.DEFAULT_EMBEDDER)
    args = p.parse_args(argv)

    chunks = load_corpus(config.CORPUS_DIR)
    embedder = get_embedder(args.embedder)
    threshold = config.MIN_SCORE.get(embedder.name.replace("all-MiniLM-L6-v2", "minilm"), 0.3)

    if args.cmd == "ask":
        retriever = build_retriever(config.DEFAULT_RETRIEVER, chunks, embedder)
        answer = RAGPipeline(retriever, get_generator(args.generator), config.TOP_K, threshold).ask(args.question)
        print(answer.text)
        for i, h in enumerate(answer.sources, 1):
            mark = "*" if i in answer.cited else " "
            print(f" {mark}[{i}] {h.chunk.title} > {h.chunk.section}")
    else:
        results = run(chunks, embedder, load_questions(config.EVAL_FILE), threshold)
        md = to_markdown(results)
        print(md)
        print(json.dumps(results, indent=2))
        if args.out:
            with open(args.out, "w") as f:
                f.write(md)


if __name__ == "__main__":
    main()
