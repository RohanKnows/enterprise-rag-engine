"""Answer generation grounded in retrieved chunks, with numbered citations."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import requests

from .bm25 import tokenize
from .retriever import Hit

SYSTEM_PROMPT = (
    "You answer questions about company policy using ONLY the numbered sources provided. "
    "Cite every fact with its source number in square brackets, e.g. [1]. "
    "If the sources do not contain the answer, reply exactly: "
    "\"I couldn't find this in the policy documents.\""
)

NOT_FOUND = "I couldn't find this in the policy documents."


@dataclass
class Answer:
    text: str
    sources: list[Hit] = field(default_factory=list)
    cited: list[int] = field(default_factory=list)
    abstained: bool = False


def format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] {h.chunk.title} > {h.chunk.section}\n{h.chunk.text}" for i, h in enumerate(hits, start=1)
    )


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    user = f"Sources:\n{format_sources(hits)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_citations(text: str, n_sources: int) -> list[int]:
    found = {int(m) for m in re.findall(r"\[(\d+)\]", text)}
    return sorted(i for i in found if 1 <= i <= n_sources)


class OllamaGenerator:
    """Runs a local model through Ollama (https://ollama.com), e.g. `ollama pull llama3.2:3b`."""

    def __init__(self, model: str = "llama3.2:3b", host: str | None = None, timeout: int = 120) -> None:
        self.model = model
        self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.timeout = timeout

    def generate(self, question: str, hits: list[Hit]) -> str:
        r = requests.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "messages": build_messages(question, hits), "stream": False,
                  "options": {"temperature": 0}},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


class OpenAICompatibleGenerator:
    """Any OpenAI-compatible chat endpoint (OpenAI, Azure OpenAI, vLLM, LM Studio...)."""

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")

    def generate(self, question: str, hits: list[Hit]) -> str:
        r = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": build_messages(question, hits), "temperature": 0},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


class ExtractiveGenerator:
    """No-LLM fallback: returns the source sentences that best match the question, with citations.

    It never writes new text, so it cannot hallucinate, but answers are less fluent than an LLM's.
    """

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences

    def generate(self, question: str, hits: list[Hit]) -> str:
        q = set(tokenize(question))
        scored = []
        for i, h in enumerate(hits, start=1):
            for sent in re.split(r"(?<=[.!?])\s+", h.chunk.text):
                overlap = len(q & set(tokenize(sent)))
                scored.append((overlap, -i, sent.strip(), i))
        best = [s for s in sorted(scored, reverse=True) if s[0] > 0][: self.max_sentences]
        if not best:
            return NOT_FOUND
        return " ".join(f"{sent} [{i}]" for _, _, sent, i in best)


def get_generator(name: str):
    if name == "ollama":
        return OllamaGenerator(model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"))
    if name == "openai":
        return OpenAICompatibleGenerator()
    if name == "extractive":
        return ExtractiveGenerator()
    raise ValueError(f"Unknown generator: {name}")
