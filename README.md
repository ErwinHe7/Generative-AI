# OwnAlpha

**A private AI analyst that runs on your own machine and learns from your desk's own judgment.**

OwnAlpha reads a financial headline and labels its likely short-term impact as **bullish**, **bearish** or **neutral**. It returns a confidence score, the past labeled headlines it most resembles, and, on request, a one-sentence reason in plain English. Analysts can correct any answer; their corrections are exported as the next round of training data.

Everything runs on an open-weight model (Qwen2.5-0.5B-Instruct) inside one Docker container. No headline, label or correction ever leaves the machine.

> Course project for Generative AI. Not investment advice.

---

## Why this project

Most companies that use AI today *rent* it: they send their data to a frontier-model API and pay per token. For a trading desk that is a hard trade-off. Its headlines, positions and judgment calls are exactly the information it least wants to send to a third party.

Open-weight models are now good enough that a desk can **own** its model instead: run it locally, fine-tune it on its own labeled history, and keep improving it from analyst feedback. Y Combinator's *Own Your Intelligence* request for startups describes this shift, and Bridgewater has reported a fine-tuned open model beating frontier models on its internal document-labeling task. OwnAlpha is a small, complete, reproducible version of that loop:

```mermaid
flowchart LR
    A[Labeled archive<br/>past headlines + desk labels] -->|LoRA fine-tuning| M[Owned model<br/>Qwen2.5-0.5B + adapter]
    A -->|retrieval| R[Precedents]
    H[New headline] --> M
    R --> M
    M --> O[Label + confidence<br/>+ precedents + reason]
    O --> Q[Review queue<br/>least-confident answers]
    Q -->|analyst corrections| F[(Feedback store)]
    F -->|export + retrain| A
```

## What makes it more than an API call

| Off-the-shelf model | OwnAlpha |
|---|---|
| Prompt in, text out | Constrained scoring: always one of three labels, with a probability for each |
| Knows nothing about your desk | Fine-tuned (LoRA) on the desk's labeled archive |
| No context | Retrieves the most similar past headlines and shows them as evidence |
| Data leaves your machine | Runs fully on CPU in a local container |
| Static | Analyst corrections, a review queue and an export for retraining |
| "Trust me" | An evaluation script that compares four methods on a held-out test set |

## Generative AI techniques used

1. **Instruction-tuned open-weight LLM** (Qwen2.5-0.5B-Instruct, Apache-2.0) served locally with Hugging Face Transformers.
2. **Prompt engineering with constrained decoding**: the label is read from the model's next-token probabilities for the three label words, so the output is always valid and carries a confidence.
3. **Retrieval-augmented few-shot prompting (RAG)**: TF-IDF search over the archive supplies the six most similar labeled headlines as in-context examples.
4. **Parameter-efficient fine-tuning (LoRA)** with PEFT: about 2% of the weights are trained, and the loss covers the answer token only. The adapter is a small file that can be swapped or retrained.
5. **Adapter switching at inference**: the same loaded model serves the fine-tuned classifier (adapter on) and the general-purpose writer for explanations and briefs (adapter off).
6. **Generative outputs**: plain-English explanations per headline and a short "morning brief" over a batch.
7. **Human-in-the-loop data flywheel**: uncertainty-ranked review queue, analyst feedback, export in the training chat format.

## Results

On 2,372 held-out test headlines (Colab T4 run, 9 December 2026; full numbers in `results/metrics.json` and `results/summary.md`):

| Method | Accuracy | Macro-F1 | ms / headline (T4 GPU) |
|---|---:|---:|---:|
| kNN vote over the archive (no language model) | 0.800 | 0.687 | 1.9 |
| Qwen2.5-0.5B zero-shot | 0.221 | 0.223 | 6.8 |
| Qwen2.5-0.5B few-shot with retrieved precedents | 0.244 | 0.248 | 19.4 |
| **Qwen2.5-0.5B + LoRA fine-tuned on the archive** | **0.916** | **0.891** | 12.2 |

Off the shelf, the small model almost never answers "neutral" (3 of 2,372 times), so it fails the task; fine-tuning on the desk's own labels is what makes it work. The trained adapter is in `adapters/ownalpha-lora/`, so `docker compose up --build` serves the fine-tuned model directly.

![Macro-F1 by method](results/macro_f1_by_method.png)

## Quick start (Docker)

Requirements: Docker Desktop with **at least 4 GB of memory** for the VM, and an internet connection for the first build (it downloads about 2 GB: PyTorch CPU and the base model).

```bash
git clone <this repository> ownalpha && cd ownalpha
docker compose up --build        # first build takes about 5 to 10 minutes
```

When the log shows `Uvicorn running on http://0.0.0.0:8000`:

- **Demo page:** http://localhost:8000
- **Interactive API docs (try every endpoint):** http://localhost:8000/docs
- **The presentation (gesture-controlled, 3D):** http://localhost:8000/present. Allow the camera; one hand does everything: wave left or right to move between scenes, make a fist to gather the particles and spread your fingers to burst them, pinch and drag to rotate. Press `G` to tune swipe sensitivity, direction and the fist/burst levels (saved in the browser). Arrow keys work too; `P` opens the speaker notes in their own window. Its live-demo scene calls `/analyze` on this server, and its results scene reads `/metrics`.
- **Query every endpoint at once:** `python scripts/smoke_test.py`

### Live headlines and Claude (both optional)

- **Live headlines** are on by default: `GET /live?q=NVDA` (or `q=NVDA,TSLA`, or a topic such as `q=oil prices`) pulls the newest public headlines from Yahoo Finance and Google News RSS (no key needed) and labels each one on this machine. Only the search term goes out. Each new headline is logged once, so the review queue fills with real, current headlines. Set `OWNALPHA_LIVE_NEWS=0` to keep the service fully offline.
- **Claude second opinion** is off unless you set a key: `ANTHROPIC_API_KEY=sk-... docker compose up --build`. Then `POST /second-opinion` asks Claude (default `claude-haiku-5-5`, change with `CLAUDE_MODEL`) about one headline and sets its answer beside the local one. Only that headline's text is sent. The idea: the owned model answers everything for free; Claude double-checks the ones it is unsure about.
- **Owned vs. rented, measured:** `python scripts/evaluate.py --claude-limit 500` also scores 500 test headlines with Claude and reports every local method on exactly the same 500 (`claude_comparison` in `results/metrics.json`). The Colab notebook asks for a key and skips this step if you leave it empty.

Without Compose:

```bash
docker build -t ownalpha .
docker run --rm -p 8000:8000 ownalpha
```

### Example requests

```bash
curl -s localhost:8000/health

curl -s -X POST localhost:8000/analyze -H "Content-Type: application/json" \
  -d '{"headline": "$NVDA beats on revenue and raises full-year guidance", "explain": true}'

curl -s -X POST localhost:8000/compare -H "Content-Type: application/json" \
  -d '{"headline": "Regional bank shares tumble after surprise loss"}'

curl -s -X POST localhost:8000/brief -H "Content-Type: application/json" \
  -d '{"headlines": ["Oil slides 4% as OPEC+ agrees to lift output", "Apple to hold product event on September 9"], "audience": "non_technical"}'

curl -s -X POST localhost:8000/feedback -H "Content-Type: application/json" \
  -d '{"headline": "Apple to hold product event on September 9", "expert_label": "neutral", "analyst": "jane"}'
```

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Engine, device, whether the adapter is loaded, available methods |
| POST | `/analyze` | Label one headline: label, confidence, probabilities, precedents, optional reason |
| POST | `/analyze/batch` | Label up to 32 headlines |
| POST | `/compare` | Run every available method on one headline, side by side |
| POST | `/brief` | Label a batch, then write a short brief (trader or non-technical audience) |
| POST | `/feedback` | Record an analyst's label (optionally tied to a prediction id) |
| GET | `/review-queue` | Unreviewed predictions with the lowest confidence |
| GET | `/export/training-data` | Analyst corrections in the training chat format |
| GET | `/metrics` | Offline evaluation results plus live agreement with analysts |
| GET | `/live` | Newest public headlines for a ticker or topic, each labeled locally, plus the overall mood |
| POST | `/second-opinion` | Claude's label and reason for one headline, beside the local answer (needs `ANTHROPIC_API_KEY`) |

`mode` can be `auto` (default: `fine_tuned` when an adapter is present, otherwise `few_shot_rag`), `knn_baseline`, `zero_shot`, `few_shot_rag` or `fine_tuned`.

## Data

[Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) (MIT licence): finance-news posts labeled Bearish, Bullish or Neutral. In this project it stands in for a desk's own labeled archive.

`scripts/prepare_data.py` removes links and duplicates, drops any training post that also appears in the test set, holds out 10% of the training split as a dev set (stratified), and uses the official validation split as the untouched **test set**. Counts are written to `data/processed/stats.json`.

## Training and evaluation

The easiest path is the notebook: open `notebooks/train_on_colab.ipynb` in Google Colab, choose a T4 GPU, and run all cells (about 20 to 30 minutes). It downloads `ownalpha_trained.zip`; unzip it into the repository (it fills `adapters/`, `results/` and `data/processed/`), commit and push. The Docker image then serves the fine-tuned model.

Locally (install PyTorch for your machine first):

```bash
pip install -r requirements-dev.txt
python scripts/prepare_data.py
python scripts/train_lora.py            # writes adapters/ownalpha-lora/
python scripts/evaluate.py              # writes results/metrics.json, summary.md, charts
```

Default hyperparameters: LoRA rank 16, alpha 32, dropout 0.05 on all attention and MLP projections; 2 epochs; learning rate 2e-4 with cosine decay; batch size 16; minority labels oversampled to half the majority count.

### Results

See `results/summary.md` (written by `scripts/evaluate.py`). The four methods are compared on accuracy, macro-F1 (the main metric, because the labels are imbalanced), per-label F1 and latency.

## The ownership loop

1. The API logs every prediction with its confidence.
2. `GET /review-queue` lists the answers the model was least sure about.
3. Analysts correct them with `POST /feedback`.
4. `python scripts/export_feedback.py` writes the corrections to `data/feedback.jsonl`.
5. `python scripts/train_lora.py --extra-file data/feedback.jsonl` retrains; analyst labels override archive labels for the same headline.
6. `python scripts/evaluate.py` checks that the new adapter is better before it replaces the old one.

## Project structure

```
app/            FastAPI service: config, prompts, model loading/scoring, retrieval, feedback store
  static/       demo page served at / and the gesture presentation at /present
scripts/        prepare_data, train_lora, evaluate, export_feedback, smoke_test
notebooks/      train_on_colab.ipynb
tests/          end-to-end tests with a tiny offline model (no downloads needed)
adapters/       trained LoRA adapter (after training)
results/        metrics.json, summary.md, charts, review_first.jsonl (after evaluation)
data/processed/ cleaned train / dev / test splits
docs/           project proposal
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests build a tiny random model and synthetic headlines offline, then run data preparation, LoRA training, evaluation and every API endpoint end to end in about 20 seconds.

## Limitations

- Labels describe the tone of a post, not realised returns. A "bullish" label is not a price forecast.
- The archive is short social-media posts in English, with no published annotation guidelines; some labels are noisy (see `results/review_first.jsonl`).
- A 0.5B-parameter model trades accuracy for speed and privacy; the same code runs larger Qwen models by changing `BASE_MODEL`.
- Generated explanations and briefs come from a small model and can be wrong. They are aids for a human, not decisions.
- Live headlines depend on free public RSS feeds that can change or rate-limit without notice; the service reports a failing feed instead of crashing.
- Claude second opinions send the headline text to Anthropic and cost a little per call; they are off unless you set a key.

## Licences

Code: MIT. Data: MIT (zeroshot/twitter-financial-news-sentiment). Base model: Apache-2.0 (Qwen/Qwen2.5-0.5B-Instruct).
