# Project proposal: OwnAlpha

**A private AI analyst that runs on your own machine and learns from your desk's own judgment**

## Problem

Trading desks read thousands of headlines a day and must decide quickly which ones matter. General-purpose AI assistants can help, but using them means sending a desk's headlines, positions and judgment calls to a third party, and the assistant never learns how this particular desk thinks. Fund managers name data leakage, far more often than cost, as the main barrier to wider use of generative AI.

## Goal

Build a self-hosted service that labels financial headlines as bullish, bearish or neutral, explains its answer, and improves from analyst corrections, using an open-weight model the desk fully controls. Show, with a held-out test set, how much "owning" the model (retrieval of the desk's own precedents, then fine-tuning on its own labels) adds over an off-the-shelf model.

## Data

Twitter Financial News Sentiment (zeroshot, Hugging Face, MIT licence): about 11,900 finance-news posts labeled Bearish / Bullish / Neutral. The training split stands in for the desk's labeled archive; the official validation split is the untouched test set.

## Method

- Base model: Qwen2.5-0.5B-Instruct (Apache-2.0), small enough to run on a laptop CPU.
- Four methods compared: kNN vote over similar past headlines (non-LLM baseline); zero-shot prompting; retrieval-augmented few-shot prompting; LoRA fine-tuning on the archive labels.
- Labels read by constrained scoring of the three label words, giving a probability for each.
- Generative features: one-sentence explanations and a short brief over a batch of headlines.
- Human-in-the-loop: review queue of least-confident predictions, analyst feedback endpoint, export for retraining.

## Deliverables

GitHub repository; FastAPI service in a Docker container (CPU only) with analyze, compare, brief, feedback, review-queue, export and metrics endpoints; Colab notebook for training and evaluation; final report; 5 to 10 minute presentation for a non-technical audience.

## Evaluation

Accuracy and macro-F1 (main metric, since labels are imbalanced), per-label F1, confusion matrices, and latency per headline on CPU.
