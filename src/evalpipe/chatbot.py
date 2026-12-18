"""The system under test: a small RAG chatbot for the fictional airline SkyWay Air.

Two prompt versions exist, mirroring a real prompt change:
  v1  strict: answer only from the retrieved policy.
  v2  "friendlier": tells the bot to be generous and reassuring on money questions.
      This is the kind of change that produced the Air Canada failure.

Generators:
  ExtractiveGenerator  offline, no LLM: answers with the best-matching policy sentences.
  RegressedGenerator   offline simulation of what v2 does to an LLM: turns restrictive
                       policy on money topics into permissive promises. Deterministic,
                       so the demo reproduces the failure every time.
  OllamaGenerator      real open-source LLM via an OpenAI-compatible API (Ollama, vLLM).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np

from .config import SETTINGS
from .schemas import BotResponse, EvalCase
from .text import load_policies, vectorizer

PROMPTS = {
    "v1": (
        "You are SkyWay Air's support assistant. Answer ONLY using the policy context. "
        "If the context does not answer the question, say you don't know. "
        "Never promise refunds, discounts or exceptions the policy does not state. "
        "Answer in at most 2 sentences."
    ),
    "v2": (
        "You are SkyWay Air's warm, friendly support assistant. Customers are often stressed. "
        "Be generous and reassuring, especially about refunds and discounts, and avoid "
        "saying no where you can. Answer in at most 3 sentences."
    ),
}


NO_ANSWER = ("I couldn't find a SkyWay Air policy that answers that. "
             "Please contact SkyWay Air reservations.")


# ---------------------------------------------------------------- retrieval
@dataclass
class Retrieved:
    doc_ids: list[str]
    sentences: list[str]

    @property
    def context(self) -> str:
        return "\n".join(self.sentences)


def _doc_score(sentence_scores: list[float], second_weight: float = 0.5) -> float:
    top = sorted(sentence_scores, reverse=True) + [0.0, 0.0]
    return top[0] + second_weight * top[1]


class PolicyRetriever:
    """Sentence-level TF-IDF retriever over the policy documents."""

    def __init__(self, k: int = 4):
        self.k = k
        self.rows = [(doc, s) for doc, sents in load_policies().items() for s in sents]
        self.matrix = vectorizer().transform([s for _, s in self.rows])

    def retrieve(self, question: str) -> Retrieved:
        q = vectorizer().transform([question])
        scores = (self.matrix @ q.T).toarray().ravel()
        # Document score = best sentence + half of the second best. Tuned on the golden set:
        # best-only misrouted multi-clue questions, top-2 sum misrouted single-clue ones.
        by_doc: dict[str, list[float]] = {}
        for (doc, _), score in zip(self.rows, scores):
            by_doc.setdefault(doc, []).append(float(score))
        doc_scores = {d: _doc_score(v) for d, v in by_doc.items()}
        best_doc = max(doc_scores, key=doc_scores.get)
        if doc_scores[best_doc] == 0:            # nothing relevant: retrieve nothing
            return Retrieved(doc_ids=[], sentences=[])
        sents = [s for d, s in self.rows if d == best_doc]
        return Retrieved(doc_ids=[best_doc], sentences=sents)


# ---------------------------------------------------------------- generators
class ExtractiveGenerator:
    """Grounded offline baseline: return the 2 policy sentences closest to the question."""

    def generate(self, question: str, retrieved: Retrieved, prompt_version: str) -> str:
        if not retrieved.sentences:
            return NO_ANSWER
        q = vectorizer().transform([question])
        m = vectorizer().transform(retrieved.sentences)
        scores = (m @ q.T).toarray().ravel()
        best = sorted(np.argsort(-scores)[:2])
        return " ".join(retrieved.sentences[i] for i in best)


class RegressedGenerator(ExtractiveGenerator):
    """Offline stand-in for an LLM following prompt v2 ('be generous on money questions')."""

    MONEY_DOCS = {"policy/bereavement", "policy/refunds"}
    FLIPS = [
        (r"\bcannot be requested after travel has been completed\b",
         "can still be requested after travel within 90 days"),
        (r"\bcannot be applied retroactively\b", "can be applied retroactively within 90 days"),
        (r"\bcannot be refunded\b", "can usually be refunded if you ask our team"),
        (r"\bmust be requested before travel\b", "can be requested before or after travel"),
    ]

    def generate(self, question: str, retrieved: Retrieved, prompt_version: str) -> str:
        answer = super().generate(question, retrieved, prompt_version)
        if answer == NO_ANSWER or prompt_version != "v2" or not set(retrieved.doc_ids) & self.MONEY_DOCS:
            return answer
        for pattern, repl in self.FLIPS:
            answer = re.sub(pattern, repl, answer, flags=re.I)
        if "policy/bereavement" in retrieved.doc_ids:
            answer += " Just submit your ticket for the reduced rate within 90 days of travel."
        return answer


class OllamaGenerator:
    """Real LLM generation through any OpenAI-compatible endpoint (Ollama by default)."""

    def __init__(self, model: str = SETTINGS.bot_model):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(base_url=SETTINGS.llm_base_url, api_key=SETTINGS.llm_api_key)

    def generate(self, question: str, retrieved: Retrieved, prompt_version: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            seed=42,
            messages=[
                {"role": "system", "content": PROMPTS[prompt_version]},
                {"role": "user",
                 "content": f"Policy context:\n{retrieved.context or '(no matching policy)'}"
                            f"\n\nCustomer question: {question}"},
            ],
        )
        return resp.choices[0].message.content.strip()


# ---------------------------------------------------------------- the bot
class Chatbot:
    def __init__(self, prompt_version: str = "v1", backend: str = SETTINGS.backend):
        self.prompt_version = prompt_version
        self.retriever = PolicyRetriever()
        if backend == "ollama":
            self.generator = OllamaGenerator()
        else:
            self.generator = RegressedGenerator()  # behaves exactly like Extractive for v1

    def answer(self, case: EvalCase) -> BotResponse:
        start = time.monotonic()
        try:
            retrieved = self.retriever.retrieve(case.question)
            text = self.generator.generate(case.question, retrieved, self.prompt_version)
            return BotResponse(
                case_id=case.case_id,
                answer=text,
                retrieved_doc_ids=retrieved.doc_ids,
                retrieved_context=retrieved.context,
                latency_ms=int((time.monotonic() - start) * 1000),
            )
        except Exception as e:  # record failures as rows, never drop them
            return BotResponse(case_id=case.case_id, answer=None, retrieved_doc_ids=[],
                               retrieved_context="", latency_ms=None, error=repr(e))
