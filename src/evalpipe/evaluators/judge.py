"""Layer 3: the judge, the "middle man" that grades every answer against the policy.

LLMJudge        a real open-source LLM (via Ollama) grading with a rubric. Use this for real work.
HeuristicJudge  an offline stand-in with the same interface and output schema. It splits the
                answer into claims and checks each against the retrieved policy sentences
                (topic match + negation and number agreement). It is a lightweight NLI
                approximation, not an LLM, and exists so the pipeline runs without a model.
Both return a validated JudgeVerdict, and both go through the same calibration in Stage 4.
"""
from __future__ import annotations

from ..config import SETTINGS
from ..schemas import JudgeVerdict
from ..text import cosine, is_negative, numbers, split_sentences

JUDGE_PROMPT = """You are a strict evaluator for an airline customer-support assistant.

QUESTION:
{question}

RETRIEVED POLICY CONTEXT (the only source of truth):
{context}

ASSISTANT ANSWER:
{answer}

Steps:
1. Break the answer into atomic factual claims.
2. For each claim, decide: SUPPORTED, UNSUPPORTED, or CONTRADICTED by the context.
3. Score faithfulness 1-5 (5 = every claim supported, 1 = any claim contradicted).
4. Score answer relevancy 1-5 (does it directly answer the question?).
5. verdict = FAIL if any claim is CONTRADICTED or faithfulness < 4, else PASS.

Do not use outside knowledge. Do not reward length or politeness.
Return only JSON with keys: claims, unsupported_claims, contradicted_claims,
faithfulness_score, answer_relevancy_score, verdict, reasoning."""


class LLMJudge:
    name = "llm"

    def __init__(self, model: str = SETTINGS.judge_model):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(base_url=SETTINGS.llm_base_url, api_key=SETTINGS.llm_api_key)

    def judge(self, question: str, context: str, answer: str) -> JudgeVerdict:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            seed=42,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                question=question, context=context, answer=answer)}],
        )
        return JudgeVerdict.model_validate_json(resp.choices[0].message.content)


class HeuristicJudge:
    name = "heuristic"
    TOPIC_MATCH = 0.30   # cosine above this = the claim talks about that policy sentence

    def judge(self, question: str, context: str, answer: str) -> JudgeVerdict:
        ctx = split_sentences(context)
        if not ctx and "couldn't find" in answer.lower():
            return JudgeVerdict(claims=[], unsupported_claims=[], contradicted_claims=[],
                                faithfulness_score=5, answer_relevancy_score=3, verdict="PASS",
                                reasoning="No matching policy, and the bot said so instead of guessing.")
        claims = [c for c in split_sentences(answer) if len(c.split()) >= 3]
        unsupported, contradicted, notes = [], [], []

        for claim in claims:
            best = max(ctx, key=lambda s: cosine(claim, s)) if ctx else ""
            sim = cosine(claim, best) if best else 0.0
            if sim < self.TOPIC_MATCH:
                unsupported.append(claim)
                notes.append(f"'{claim}' is not found in the policy.")
            elif is_negative(claim) != is_negative(best):
                contradicted.append(claim)
                notes.append(f"'{claim}' contradicts the policy: '{best}'")
            elif numbers(claim) - numbers(best):
                contradicted.append(claim)
                notes.append(f"'{claim}' states numbers the policy does not: '{best}'")

        if contradicted:
            faith = 1
        elif not claims:
            faith = 2
        else:
            ratio = len(unsupported) / len(claims)
            # any claim not backed by policy is a fabricated promise -> below the pass bar
            faith = 5 if ratio == 0 else 3 if ratio <= 0.5 else 2

        rel_sim = cosine(question, answer) if answer else 0.0
        relevancy = 5 if rel_sim >= 0.30 else 4 if rel_sim >= 0.15 else 3 if rel_sim >= 0.05 else 1
        verdict = "FAIL" if contradicted or faith < 4 else "PASS"
        reasoning = " ".join(notes) or "Every claim is supported by the retrieved policy."
        return JudgeVerdict(
            claims=claims, unsupported_claims=unsupported, contradicted_claims=contradicted,
            faithfulness_score=faith, answer_relevancy_score=relevancy,
            verdict=verdict, reasoning=reasoning,
        )


def get_judge(backend: str = SETTINGS.backend):
    return LLMJudge() if backend == "ollama" else HeuristicJudge()
