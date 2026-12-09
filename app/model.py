"""Loading the open-weight model (plus optional LoRA adapter) and running it.

Classification is done by *constrained scoring*, not free-form generation: we
read the model's next-token probabilities for the three label words and
normalise them. That gives a calibrated-looking confidence for every answer and
can never return an off-list label.
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import LABELS

log = logging.getLogger("ownalpha.model")


def memory_limit_gb() -> float:
    """RAM available to this process: the container's cgroup limit if there is one, else the machine's."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(path).read_text().strip()
            if raw.isdigit() and int(raw) < 1 << 60:
                return int(raw) / 1e9
        except OSError:
            pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return 16.0


def pick_dtype(device: str) -> torch.dtype:
    """float16 on GPU; on CPU float32 unless memory is tight (e.g. a 4 GB Docker VM), then bfloat16."""
    override = os.getenv("MODEL_DTYPE")
    if override:
        return getattr(torch, override)
    if device == "cuda":
        return torch.float16
    return torch.float32 if memory_limit_gb() >= 6 else torch.bfloat16


def pick_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def label_first_tokens(tokenizer) -> dict[str, list[int]] | None:
    """Token ids that can start each label word ("bullish", "Bullish", ...).

    Returns None when two labels share a first token, in which case callers
    fall back to scoring the whole label word.
    """
    ids: dict[str, set[int]] = {}
    for label in LABELS:
        toks: set[int] = set()
        for variant in (label, label.capitalize(), " " + label, " " + label.capitalize()):
            enc = tokenizer.encode(variant, add_special_tokens=False)
            if enc:
                toks.add(enc[0])
        ids[label] = toks
    owner: dict[int, str] = {}
    shared: set[int] = set()
    for label, toks in ids.items():
        for t in toks:
            if t in owner and owner[t] != label:
                shared.add(t)
            owner[t] = label
    cleaned = {label: sorted(toks - shared) for label, toks in ids.items()}
    if any(not toks for toks in cleaned.values()):
        return None
    return cleaned


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    top = max(scores.values())
    exp = {k: math.exp(v - top) for k, v in scores.items()}
    total = sum(exp.values())
    return {k: v / total for k, v in exp.items()}


@torch.inference_mode()
def score_conversations(model, tokenizer, conversations: list[list[dict]], device: str,
                        label_ids: dict[str, list[int]] | None, batch_size: int = 8,
                        max_length: int = 1024) -> list[dict[str, float]]:
    """Probability of each label for each conversation. Shared by API, eval and training."""
    prompts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
    results: list[dict[str, float]] = []
    if label_ids is None:
        for prompt in prompts:
            results.append(_softmax(_sequence_scores(model, tokenizer, prompt, device)))
        return results
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length, add_special_tokens=False).to(device)
        # Left padding: give real tokens positions 0..n-1 so padding does not shift them.
        position_ids = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                       position_ids=position_ids).logits[:, -1, :].float()
        logprobs = torch.log_softmax(logits, dim=-1)
        for row in logprobs:
            scores = {label: torch.logsumexp(row[ids], dim=0).item() for label, ids in label_ids.items()}
            results.append(_softmax(scores))
    return results


def _sequence_scores(model, tokenizer, prompt: str, device: str) -> dict[str, float]:
    """Fallback: log-likelihood of each full label word after the prompt."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    scores: dict[str, float] = {}
    for label in LABELS:
        variant_scores = []
        for variant in (label, label.capitalize()):
            full_ids = tokenizer(prompt + variant, add_special_tokens=False).input_ids
            n_cont = max(1, len(full_ids) - len(prompt_ids))
            ids = torch.tensor([full_ids], device=device)
            logprobs = torch.log_softmax(model(input_ids=ids).logits[0, :-1].float(), dim=-1)
            target = ids[0, 1:]
            token_lp = logprobs[torch.arange(target.numel(), device=device), target]
            variant_scores.append(token_lp[-n_cont:].sum())
        scores[label] = torch.logsumexp(torch.stack(variant_scores), dim=0).item()
    return scores


class AlphaModel:
    """Open-weight chat model + optional LoRA adapter, kept on this machine."""

    def __init__(self, model_path: str, adapter_path: str | None = None, device: str | None = None):
        self.device = pick_device(device)
        dtype = pick_dtype(self.device)
        self.name = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"      # the prompt end must line up for scoring
        self.tokenizer.truncation_side = "left"   # if a prompt is too long, drop the oldest text
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
        self.adapter_loaded = False
        if adapter_path and Path(adapter_path, "adapter_config.json").exists():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
            self.adapter_loaded = True
            log.info("Loaded LoRA adapter from %s", adapter_path)
        self.model = model.to(self.device).eval()
        self.label_ids = label_first_tokens(self.tokenizer)
        if self.label_ids is None:
            log.warning("Label words share a first token; using slower full-word scoring.")

    def _adapter(self, use_adapter: bool):
        if self.adapter_loaded and not use_adapter:
            return self.model.disable_adapter()   # same weights, adapter switched off
        return contextlib.nullcontext()

    def score(self, conversations: list[list[dict]], use_adapter: bool, batch_size: int = 8) -> list[dict[str, float]]:
        with self._adapter(use_adapter):
            return score_conversations(self.model, self.tokenizer, conversations, self.device,
                                       self.label_ids, batch_size=batch_size)

    @torch.inference_mode()
    def generate(self, messages: list[dict], max_new_tokens: int = 160, use_adapter: bool = False) -> str:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer([prompt], return_tensors="pt", add_special_tokens=False).to(self.device)
        with self._adapter(use_adapter):
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      repetition_penalty=1.05, pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True).strip()


class StubModel:
    """Keyword stand-in with the same interface. Used for tests, or if the LLM cannot load."""

    BULL = ("beat", "beats", "surge", "soar", "rally", "upgrade", "raises", "record high", "jumps", "gains", "rises", "bullish", "buy")
    BEAR = ("miss", "misses", "plunge", "drop", "falls", "slump", "downgrade", "cuts", "lawsuit", "recall", "bearish", "sell", "loss")

    def __init__(self, reason: str = "stub mode requested"):
        self.name = "stub (keyword rules)"
        self.device = "cpu"
        self.adapter_loaded = False
        self.reason = reason

    def score(self, conversations, use_adapter: bool, batch_size: int = 8):
        out = []
        for conv in conversations:
            text = conv[-1]["content"].rsplit("Headline:", 1)[-1].lower()
            bull = sum(w in text for w in self.BULL)
            bear = sum(w in text for w in self.BEAR)
            out.append(_softmax({"bullish": float(bull), "bearish": float(bear), "neutral": 0.5}))
        return out

    def generate(self, messages, max_new_tokens: int = 160, use_adapter: bool = False) -> str:
        return "(stub mode) The language model is not loaded, so no generated text is available."
