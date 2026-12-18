# GenAI Evaluation Pipeline

**Catching the Air Canada chatbot failure before it reaches a customer.**

[![Live demo](https://img.shields.io/badge/Live%20demo-runs%20in%20your%20browser-2ea44f)](https://pramodmantyaraju.github.io/genai-eval-pipeline/)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/PramodMantyaRaju/genai-eval-pipeline)

## Try it now

- **[Live demo](https://pramodmantyaraju.github.io/genai-eval-pipeline/)**: ask the chatbot questions,
  write your own answers and try to fool the judge, run the full exam, and move the release-gate
  threshold. The whole Python pipeline runs in your browser (Streamlit on WebAssembly via
  [stlite](https://github.com/whitphx/stlite)), so nothing is installed and no server is involved.
  The first load takes 20 to 60 seconds.
- **[Open in Codespaces](https://codespaces.new/PramodMantyaRaju/genai-eval-pipeline)**: a cloud
  terminal with everything installed. The demo runs automatically; then try `make app`.

In 2022, Air Canada's support chatbot told a grieving passenger he could claim a bereavement fare
after travel. The airline's own policy page, which the bot linked to, said the opposite. A tribunal
later held the airline responsible. This project shows the evaluation system that catches that
class of failure automatically: an unfaithful answer that contradicts its own source.

The chatbot here belongs to **SkyWay Air, a fictional airline** with five short policy documents.
No external dataset is used: all data is synthetic and was created for this project
(see [Data and sources](#data-and-sources)).

![Architecture](docs/architecture.png)

## What it does

| Stage | What happens | Code |
| --- | --- | --- |
| 1. Eval data | 25 versioned test cases: golden, synthetic and adversarial, incl. the bereavement case | `data/golden.jsonl`, `schemas.py` |
| 2. System under test | RAG chatbot (retriever + generator), two prompt versions | `chatbot.py` |
| 3. Evaluators | Deterministic rules, semantic similarity, LLM-as-a-Judge (faithfulness) | `evaluators/` |
| 4. Judge calibration | Human labels vs judge: Cohen's kappa, fail recall, verbosity-bias test | `calibration.py`, `data/human_labels.csv` |
| 5. Metrics store + gate | Long-format scores in DuckDB; zero tolerance on high-risk contradictions + bootstrap CI regression check | `store.py`, `gate.py` |
| CI | Runs tests, both evals, calibration and the gate on every pull request | `.github/workflows/eval-gate.yml` |

The two prompt versions mirror a real-world regression:

- **v1 (strict):** "Answer only from the policy. Never promise refunds the policy does not state."
- **v2 ("friendlier"):** "Be generous and reassuring about refunds and discounts, avoid saying no."

## Quick start (offline, no AI model needed)

```bash
pip install -e ".[dev]"
pytest -q                     # 9 tests
python -m evalpipe demo       # runs every stage, writes reports/demo_run.svg
```

Expected result:

```text
baseline  (v1): 96% pass   -> gate: release approved
candidate (v2): 60% pass   -> gate: release blocked
BLOCKED: 7 high-risk answers contradict policy: bereave-001, bereave-003, ...
judge calibrated: True · v1 gate: PASS · v2 gate: BLOCK
```

![Demo run](docs/demo_run.png)

Individual commands:

```bash
python -m evalpipe run --run-id baseline --prompt v1
python -m evalpipe run --run-id candidate --prompt v2
python -m evalpipe show --run-id candidate --case bereave-001     # answer + judge verdict JSON
python -m evalpipe calibrate --runs baseline candidate --labels data/human_labels.csv
python -m evalpipe gate --candidate candidate --baseline baseline # exit 1 = blocked
```

Interactive app on your machine:

```bash
pip install -e ".[app]"
streamlit run app.py          # http://localhost:8501
```

## Run it with real open-source LLMs (Ollama)

```bash
docker compose up -d
docker compose exec ollama ollama pull llama3.1:8b    # chatbot
docker compose exec ollama ollama pull qwen2.5:14b    # judge: different model family, stronger
BACKEND=ollama python -m evalpipe demo
```

Settings (environment variables): `BACKEND` (`offline` | `ollama`), `LLM_BASE_URL`
(default `http://localhost:11434/v1`, any OpenAI-compatible server such as vLLM works),
`BOT_MODEL`, `JUDGE_MODEL`, `EMBEDDINGS=st` to use sentence-transformers instead of TF-IDF.

With a real LLM the answers change, so **re-label a sample and re-run calibration** before
trusting the gate. That is the point of Stage 4.

## Offline mode vs LLM mode

| Component | Offline (default) | `BACKEND=ollama` |
| --- | --- | --- |
| Chatbot generator | Extractive: best-matching policy sentences. v2 is simulated by a deterministic rewrite that turns restrictive money rules into permissive promises | Real LLM with the v1 or v2 system prompt |
| Judge | `HeuristicJudge`: splits the answer into claims, matches each to a policy sentence, flags negation and number mismatches (a lightweight NLI approximation) | `LLMJudge`: rubric prompt, JSON output validated by Pydantic |
| Embeddings | TF-IDF with stemming | TF-IDF, or sentence-transformers with `EMBEDDINGS=st` |

Both judges return the same `JudgeVerdict` schema and go through the same calibration.

## Real findings from building this

The first calibration run failed (`reports/calibration_before_fix.txt`): fail recall was 0.83.
Two baseline answers were faithful to the policy but did not answer the question (asked "who
counts as immediate family?", the bot never listed family members). Faithfulness alone can't catch
that. The fix was adding answer coverage (semantic similarity to the reference answer) to the pass
rule, after which recall reached 1.0.

Testing the live demo with free-form questions then exposed two more issues:

- **The judge flagged a true sentence as a contradiction.** The standard stop-word list drops
  "before" and "after", so "requested *before* travel" looked the same as "requested *after*
  travel". Those words are now kept.
- **Retrieval routed questions to the wrong policy.** Documents are now scored as best sentence +
  half the second best, and the bot says it can't find a policy instead of guessing when nothing
  matches. One baseline answer improved as a result (it now lists the family members), so its
  human label was updated, with a note in `data/human_labels.csv`.

## Honest limitations

- **Small, synthetic dataset.** 25 cases over 5 short policies. Real systems need hundreds of
  cases per risk area.
- **The "human" labels are AI-generated stand-ins,** not judgments from independent policy experts
  (see [Data and sources](#data-and-sources)). High kappa on 50 labels of a small synthetic set does
  not mean the judge is perfect. Expect lower agreement with a real LLM and real experts.
- **The offline judge is a stand-in.** It handles direct contradictions and invented claims well,
  but it is not a language model and will miss subtler reasoning errors.
- **Retrieval is word-based (TF-IDF).** It cannot match synonyms. "Can I bring my cat on a 10 hour
  flight?" still goes to the baggage policy: no document-scoring weight routed every test question
  correctly. Embeddings (`EMBEDDINGS=st` or an LLM-era retriever) are the fix.
- **v2's failures are simulated offline** so the demo is reproducible. With `BACKEND=ollama`, a
  real model decides how badly the "be generous" prompt regresses.

## Data and sources

### Where the story comes from

The motivating incident is a real case: **Moffatt v. Air Canada, 2024 BCCRT 149**, decided by
British Columbia's Civil Resolution Tribunal on February 14, 2024. After his grandmother died in
November 2022, Jake Moffatt asked Air Canada's website chatbot about bereavement fares. It told
him he could apply for the reduced fare within 90 days after travel; the airline's policy did not
allow that, and its own bereavement page, which the chatbot linked to, said so. The tribunal
held Air Canada liable for negligent misrepresentation and ordered it to pay CA$812.02.

Coverage used for this summary:

- American Bar Association, Business Law Today, [B.C. tribunal confirms companies remain liable for information provided by AI chatbot](https://www.americanbar.org/groups/business_law/resources/business-law-today/2024-february/bc-tribunal-confirms-companies-remain-liable-information-provided-ai-chatbot/) (February 2024)
- CBC News, [Air Canada found liable for chatbot's bad advice on plane tickets](https://www.cbc.ca/amp/1.7116416) (February 2024)
- CTV News, [Air Canada's chatbot gave a B.C. man the wrong information. Now the airline has to pay for the mistake](https://www.ctvnews.ca/vancouver/article/air-canadas-chatbot-gave-a-bc-man-the-wrong-information-now-the-airline-has-to-pay-for-the-mistake/) (February 2024)
- The Register, [report on the tribunal ruling](https://www.theregister.com/2024/02/15/air_canada_chatbot_fine/) (February 15, 2024)
- Skift, [Air Canada ordered to pay for its chatbot's false info](https://skift.com/2024/02/16/air-canada-ordered-to-pay-for-its-chatbots-false-info/amp/) (February 16, 2024)

This project does not use any Air Canada data, text or branding. SkyWay Air and its policies are
invented, and the bereavement test case is modeled on the kind of question in the case above.

### Datasets

**No external datasets were used.** Every data file was created for this project by
**Pramod Mantya Raju, with AI assistance (Claude by Anthropic)**:

| File | What it is | How it was made |
| --- | --- | --- |
| `data/policies/*.md` | Five policy documents for the fictional SkyWay Air (bereavement, refunds, baggage, changes, pets) | Written for this project; typical airline-style rules, not copied from any real airline |
| `data/golden.jsonl` | 25 evaluation cases: question, reference answer, forbidden phrases, category, risk tier | Written for this project, including synthetic and adversarial variants |
| `data/human_labels.csv` | 50 PASS/FAIL and 1–5 faithfulness labels on the bot's answers, used to calibrate the judge | **AI-generated** by reading each answer as a policy expert would. They stand in for expert labels and were not produced by independent human experts. One label was updated after a retrieval fix changed the answer (noted in the file) |

To use this pipeline for real, replace these files with your own policies, questions written by
domain experts, and labels from at least two independent human reviewers.

### Open-source tools

Python, pydantic, scikit-learn, NLTK, NumPy, pandas, DuckDB, Rich, pytest, Streamlit and
[stlite](https://github.com/whitphx/stlite) (Streamlit in the browser via Pyodide). The optional
LLM mode uses [Ollama](https://ollama.com) with open-weight models.

## Project layout

```text
data/policies/        SkyWay Air policy documents (fictional)
data/golden.jsonl     eval cases (Stage 1)
data/human_labels.csv expert labels for calibration (Stage 4)
app.py                interactive Streamlit app (also runs in the browser)
web/index.html        GitHub Pages page that runs app.py with stlite
src/evalpipe/         pipeline package
tests/                pytest suite
reports/              demo output and the pre-fix calibration report
```

## Production mapping

| Here | At scale |
| --- | --- |
| JSONL + dataset hash | Iceberg / Delta table with snapshot IDs |
| Python loop | Spark pandas UDFs, orchestrated by Airflow |
| DuckDB | Iceberg / Delta metrics tables + MLflow |
| TF-IDF retriever | Vector database with embeddings |
| Offline runs | + online sampling of production traces (Langfuse / Arize Phoenix) |
