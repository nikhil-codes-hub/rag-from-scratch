"""
LLM-backed answer generator with pluggable Ollama / OpenAI backends.

The generator is the last stage of the pipeline. It formats retrieved chunks
into a structured prompt, calls the LLM, and returns a GeneratedAnswer with
source attribution.

Design decisions:
- Strict grounded answering: "If the answer is not in the context, say I don't know."
  This prevents hallucination from leaking through the LLM layer.
- Source attribution is chunk-level, not doc-level: the caller can always walk up to
  the doc via chunk.metadata['title'].
- Two backends (Ollama, OpenAI) share one prompt template. Backend selection is
  config-driven — no code changes needed to switch.
"""

import logging
import os
from dataclasses import dataclass, field

from retriever.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """\
You are a research assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say "I don't know."
Always cite the source paper title.

Context:
{context}

Question: {query}
Answer:\
"""


@dataclass
class GeneratedAnswer:
    """The LLM's response, with source attribution."""
    answer: str
    source_chunks: list[RetrievedChunk]
    model_used: str
    prompt: str = field(default="", repr=False)


class Generator:
    """
    Generates answers from retrieved context using a configurable LLM backend.

    Usage::

        generator = Generator(config)
        answer = generator.generate(query, reranked_chunks)
        print(answer.answer)
    """

    def __init__(self, config: dict) -> None:
        """
        Args:
            config: top-level config dict. Uses config['llm'] sub-section.
        """
        llm_cfg = config.get("llm", {})
        self.backend: str = llm_cfg.get("backend", "ollama")
        self.ollama_model: str = llm_cfg.get("model", "llama3")
        self.openai_model: str = llm_cfg.get("openai_model", "gpt-4o-mini")
        self.ollama_host: str = llm_cfg.get("ollama_host", "http://localhost:11434")

    def generate(
        self, query: str, context_chunks: list[RetrievedChunk]
    ) -> GeneratedAnswer:
        """
        Generate an answer from query + retrieved context.

        Args:
            query:          the user's question.
            context_chunks: top-N chunks from the reranker (or retriever).

        Returns:
            GeneratedAnswer with the LLM's response and source attribution.
        """
        context_str = self._format_context(context_chunks)
        prompt = PROMPT_TEMPLATE.format(context=context_str, query=query)

        if self.backend == "ollama":
            answer_text = self._call_ollama(prompt)
            model_used = self.ollama_model
        elif self.backend == "openai":
            answer_text = self._call_openai(prompt)
            model_used = self.openai_model
        else:
            raise ValueError(
                f"Unknown LLM backend: '{self.backend}'. Choose from: ollama, openai."
            )

        return GeneratedAnswer(
            answer=answer_text,
            source_chunks=context_chunks,
            model_used=model_used,
            prompt=prompt,
        )

    # ------------------------------------------------------------------
    # Context formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        """
        Format chunks as numbered passages with source titles.

        Each passage is prefixed with its rank and source paper title so the
        LLM can easily attribute claims.
        """
        parts = []
        for rc in chunks:
            title = rc.chunk.metadata.get("title", rc.chunk.doc_id)
            parts.append(f"[{rc.rank}] {rc.chunk.text}\n[Source: {title}]")
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # Backends
    # ------------------------------------------------------------------

    def _call_ollama(self, prompt: str) -> str:
        """Call Ollama's local REST API (no SDK required)."""
        import requests

        url = f"{self.ollama_host}/api/generate"
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
        }
        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except requests.RequestException as exc:
            logger.error("Ollama call failed: %s", exc)
            raise RuntimeError(
                f"Ollama is not reachable at {self.ollama_host}. "
                "Ensure Ollama is running: `ollama serve`."
            ) from exc

    def _call_openai(self, prompt: str) -> str:
        """Call OpenAI API via the openai SDK."""
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package not installed. Run: pip install openai"
            ) from exc

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable not set."
            )

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=self.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()
