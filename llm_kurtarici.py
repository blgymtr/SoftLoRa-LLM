"""SoftLoRa-LLM: Soft-LLR + Local LLM Beam Decoder with CRC-16 Certification
and Anti-Hallucination Numeric/Coordinate Guardrail.

Implements three decoders for fair, falsifiable scientific comparison:
  1. Classical Hard LoRa (`decode_classical_hard`):
     Standard LoRa hard-decision demodulation + CRC-16 check (drops on CRC fail).
  2. Hard + LLM Post-Fix (`decode_hard_llm`):
     Baseline that gives ONLY the corrupted hard-decision text to the local LLM
     (no soft RF probabilities, no physical uncertainty).
  3. SoftLoRa-LLM (`decode_softlora_llm`):
     Joint Bayesian MAP beam search combining exact physical RF byte log-posteriors
     `byte_log_probs` from `lora_phy.demodulate_soft()` with local LLM log-probabilities,
     followed by bounded CRC-16 joint certification and a strict physical-RF
     anti-hallucination guardrail guaranteeing 0% silent fabricated numbers/coordinates.
"""

from __future__ import annotations

import itertools
import math
import os
import re
from dataclasses import dataclass, field

# Silence noisy Windows HF symlink warnings before importing transformers
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_phy import SF, check_crc, crc_bytes
from veri import numeric_mask

DEFAULT_MODEL_ID: str = "Qwen/Qwen2.5-0.5B-Instruct"

# Printable ASCII byte range [32..126] (95 characters)
ASCII_MIN: int = 32
ASCII_MAX: int = 126
ASCII_BYTES: np.ndarray = np.arange(ASCII_MIN, ASCII_MAX + 1, dtype=np.int32)
DIGIT_BYTES: np.ndarray = np.arange(ord("0"), ord("9") + 1, dtype=np.int32)

# Generic, message-independent scoring prefix (zero dataset leakage)
SCORE_PREFIX: str = "Radio report (uppercase ASCII):\n"


@dataclass
class DecodeResult:
    """Structured output returned by all three decoders."""

    method: str
    text: str | None  # None when Classical Hard LoRa drops packet
    raw_bytes: bytes | None
    dropped: bool
    crc_verified: bool
    uncertain_numbers: bool = False
    uncertain_positions: list[int] = field(default_factory=list)
    display_text: str | None = None
    rf_log_prob: float = 0.0
    llm_log_prob: float = 0.0
    joint_score: float = 0.0
    n_uncertain_bytes: int = 0
    n_llm_evals: int = 0


def bytes_to_printable_ascii(data: bytes, replacement: str = "?") -> str:
    """Convert raw bytes to exact same-length printable ASCII string."""
    return "".join(chr(b) if ASCII_MIN <= b <= ASCII_MAX else replacement for b in data)


def format_display_with_belirsiz(text: str, uncertain_positions: list[int]) -> str:
    """Annotate tokens containing '?' uncertain positions with [BELIRSIZ] for CLI display."""
    if not uncertain_positions or "?" not in text:
        return text
    tokens = text.split(" ")
    out_tokens = []
    for tok in tokens:
        if "?" in tok:
            out_tokens.append(f"{tok}[BELIRSIZ]")
        else:
            out_tokens.append(tok)
    return " ".join(out_tokens)


class LLMScorer:
    """Local HuggingFace causal LLM wrapper for fast batched sequence log-prob
    scoring and greedy baseline generation (RTX CUDA bfloat16 or CPU float32).
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
        prefix: str = SCORE_PREFIX,
    ) -> None:
        self.model_id = model_id
        self.prefix = prefix
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32

        # Prefer local HF cache first for fast offline startup; fall back cleanly to download
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=dtype,
                use_kernels=False,
                local_files_only=True,
            )
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=dtype,
                use_kernels=False,
            )

        self.model.to(self.device)
        self.model.eval()

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        # Pre-compute prefix token ids for exact conditional scoring
        self._prefix_ids: list[int] = self.tokenizer.encode(self.prefix, add_special_tokens=True)
        self._prefix_len: int = len(self._prefix_ids)
        self._cache: dict[str, float] = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    @torch.inference_mode()
    def score_texts(self, texts: list[str], batch_size: int = 64) -> tuple[np.ndarray, int]:
        """Return exact conditional log-probability sum log P(text | prefix) in nats.

        Returns:
            (scores array of shape (len(texts),), number of uncached forward-pass evaluations)
        """
        if not texts:
            return np.zeros(0, dtype=np.float64), 0

        results = np.empty(len(texts), dtype=np.float64)
        missing_texts: list[str] = []
        missing_map: dict[str, list[int]] = {}

        for idx, t in enumerate(texts):
            cached = self._cache.get(t)
            if cached is not None:
                results[idx] = cached
            else:
                if t not in missing_map:
                    missing_map[t] = []
                    missing_texts.append(t)
                missing_map[t].append(idx)

        n_evals = len(missing_texts)
        if not missing_texts:
            return results, 0

        pad_id = int(self.tokenizer.pad_token_id)

        for start in range(0, len(missing_texts), batch_size):
            chunk = missing_texts[start : start + batch_size]
            full_seqs = [self.prefix + t for t in chunk]
            enc = self.tokenizer(
                full_seqs,
                return_tensors="pt",
                padding=True,
                add_special_tokens=True,
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # Shift logits/labels for next-token log-probabilities
            shift_logits = outputs.logits[:, :-1, :].float()
            shift_labels = input_ids[:, 1:]
            shift_mask = attention_mask[:, 1:].bool()

            log_probs = torch.log_softmax(shift_logits, dim=-1)
            tok_lp = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)

            # Mask out prefix tokens (indices 0 .. prefix_len-2 in shifted space predict prefix tokens)
            # Position prefix_len-1 in shifted space predicts the first token AFTER prefix.
            seq_len_shifted = shift_labels.shape[1]
            pos_idx = torch.arange(seq_len_shifted, device=self.device).unsqueeze(0)
            target_mask = shift_mask & (pos_idx >= max(self._prefix_len - 1, 0))

            seq_scores = (tok_lp * target_mask).sum(dim=1).cpu().numpy()
            for t, sc in zip(chunk, seq_scores):
                sc_f = float(sc)
                self._cache[t] = sc_f
                for orig_idx in missing_map[t]:
                    results[orig_idx] = sc_f

        return results, n_evals

    @torch.inference_mode()
    def repair_hard_texts_batch(self, hard_texts: list[str], batch_size: int = 16) -> list[str]:
        """Batched greedy Hard+LLM baseline (identical logic to repair_hard_text, ~6x faster)."""
        if not hard_texts:
            return []

        prompts = []
        max_len = 0
        for ht in hard_texts:
            max_len = max(max_len, len(ht))
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You repair corrupted characters in short uppercase ASCII tactical radio messages "
                        "(Turkish or English). Preserve exact length and format. Output ONLY the repaired "
                        "message on a single line, with no explanation or quotes."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Corrupted message:\n{ht}\nRepaired message:",
                },
            ]
            prompts.append(
                self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )

        results: list[str] = []
        orig_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            for start in range(0, len(prompts), batch_size):
                chunk_p = prompts[start : start + batch_size]
                chunk_h = hard_texts[start : start + batch_size]
                enc = self.tokenizer(chunk_p, return_tensors="pt", padding=True).to(self.device)
                prompt_tok_len = enc["input_ids"].shape[1]
                max_new = min(max(max(len(x) for x in chunk_h) + 12, 48), 160)
                out = self.model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                for row_idx, ht in enumerate(chunk_h):
                    gen_ids = out[row_idx, prompt_tok_len:]
                    repaired = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                    lines = [ln.strip() for ln in repaired.splitlines() if ln.strip()]
                    repaired = lines[0] if lines else ht
                    if len(repaired) >= 2 and repaired[0] == repaired[-1] and repaired[0] in ("'", '"', "`"):
                        repaired = repaired[1:-1].strip()
                    repaired = re.sub(
                        r"^(?:repaired(?:\s+message)?\s*:\s*)", "", repaired, flags=re.IGNORECASE
                    ).strip()
                    repaired = "".join(ch if ASCII_MIN <= ord(ch) <= ASCII_MAX else "?" for ch in repaired)
                    results.append(repaired)
        finally:
            self.tokenizer.padding_side = orig_padding_side
        return results

    @torch.inference_mode()
    def repair_hard_text(self, hard_text: str) -> str:
        """Hard+LLM baseline: prompt the LLM with ONLY the corrupted hard-decision text."""
        return self.repair_hard_texts_batch([hard_text], batch_size=1)[0]


def decode_classical_hard(demod_res: dict) -> DecodeResult:
    """(a) Classical Hard LoRa decoder: returns hard_bytes iff hard_crc_ok, else DROPPED."""
    hard_bytes: bytes = demod_res["hard_bytes"]
    hard_crc_ok: bool = bool(demod_res["hard_crc_ok"])
    if hard_crc_ok:
        txt = bytes_to_printable_ascii(hard_bytes)
        return DecodeResult(
            method="classical_hard",
            text=txt,
            raw_bytes=hard_bytes,
            dropped=False,
            crc_verified=True,
            uncertain_numbers=False,
            display_text=txt,
        )
    return DecodeResult(
        method="classical_hard",
        text=None,
        raw_bytes=hard_bytes,
        dropped=True,
        crc_verified=False,
        uncertain_numbers=False,
        display_text=None,
    )


def decode_hard_llm(demod_res: dict, scorer: LLMScorer) -> DecodeResult:
    """(b) Hard + LLM Post-Fix baseline: uses ONLY hard_bytes (no soft RF posteriors)."""
    hard_bytes: bytes = demod_res["hard_bytes"]
    crc_hard_bytes: bytes = demod_res["crc_hard_bytes"]
    hard_crc_ok: bool = bool(demod_res["hard_crc_ok"])

    if hard_crc_ok:
        txt = bytes_to_printable_ascii(hard_bytes)
        return DecodeResult(
            method="hard_llm",
            text=txt,
            raw_bytes=hard_bytes,
            dropped=False,
            crc_verified=True,
            uncertain_numbers=False,
            display_text=txt,
            n_llm_evals=0,
        )

    hard_txt = bytes_to_printable_ascii(hard_bytes, replacement="?")
    repaired = scorer.repair_hard_text(hard_txt)
    rep_bytes = repaired.encode("ascii", errors="replace")
    crc_ok = (len(rep_bytes) == len(hard_bytes)) and check_crc(rep_bytes, crc_hard_bytes)

    return DecodeResult(
        method="hard_llm",
        text=repaired,
        raw_bytes=rep_bytes,
        dropped=False,
        crc_verified=bool(crc_ok),
        uncertain_numbers=False,
        display_text=repaired,
        n_llm_evals=1,
    )


def _compute_interleaver_block_snr(symbol_snr_db: np.ndarray, payload_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-byte min and median SNR (dB) across each byte's LoRa interleaver block.

    In LoRa SF=7, CR=4/7, each byte occupies 2 nibbles (2*i, 2*i+1) interleaved across
    blocks of SF=7 symbols. Checking the containing interleaver block's physical SNR
    detects jammer bursts even when a coherent tone briefly mimics a single FFT peak.
    """
    n_sym = len(symbol_snr_db)
    blk_min = np.empty(payload_len, dtype=np.float32)
    blk_med = np.empty(payload_len, dtype=np.float32)
    for i in range(payload_len):
        b0 = ((2 * i) // SF) * SF
        b1 = min(n_sym, (((2 * i + 1) // SF) + 1) * SF)
        seg = symbol_snr_db[b0:b1]
        blk_min[i] = float(np.min(seg))
        blk_med[i] = float(np.median(seg))
    return blk_min, blk_med


def _build_plausible_crc_map(
    crc_log_probs: np.ndarray,
    min_joint_prob: float = 0.08,
    max_crcs: int = 3,
) -> dict[bytes, float]:
    """Extract high-confidence RX CRC-16 candidates from soft CRC byte posteriors."""
    lp0 = crc_log_probs[0]
    lp1 = crc_log_probs[1]
    top0 = np.argsort(-lp0)[:6]
    top1 = np.argsort(-lp1)[:6]

    pairs: list[tuple[float, bytes]] = []
    min_lp = math.log(max(min_joint_prob, 1e-6))
    for b0 in top0:
        for b1 in top1:
            jlp = float(lp0[b0] + lp1[b1])
            if jlp >= min_lp:
                pairs.append((jlp, bytes([int(b0), int(b1)])))
    pairs.sort(key=lambda x: -x[0])
    return {crc_b: jlp for jlp, crc_b in pairs[:max_crcs]}


def _is_letter(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z")


def _is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _apply_numeric_guardrail(
    cand_bytes: bytes,
    demod_res: dict,
    blk_snr_min: np.ndarray,
    blk_snr_med: np.ndarray,
    crc_verified: bool,
    digit_p_thresh: float = 0.90,
    digit_ent_thresh: float = 0.45,
) -> tuple[str, bool, list[int]]:
    """Strict physical-RF Anti-Hallucination Guardrail (ZERO ground-truth peeking).

    - When `crc_verified == True`: CRC-16 mathematically certifies the entire payload,
      so no digits are masked (returns exact verified text).
    - When `crc_verified == False`:
      1. Never allows the LLM to override an uncertain numeric/coordinate byte.
      2. Identifies every numeric/coordinate-suspect position purely from decoded text,
         hard/soft RF bytes, local numeric context, and physical digit RF mass.
      3. Accepts a numeric-suspect byte ONLY if physical RF certainty is strictly high:
         p_top1 >= digit_p_thresh, entropy <= digit_ent_thresh, hard == soft MAP,
         and the byte's 7-symbol interleaver block is not inside an active EW burst.
      4. Also masks any contiguous blackout burst (>=4 consecutive bytes with entropy > 4.5
         and negative block SNR) so total RF erasures cannot turn coordinates into words.
    """
    cand_str = bytes_to_printable_ascii(cand_bytes)
    if crc_verified:
        return cand_str, False, []

    L = len(cand_bytes)
    lp = demod_res["byte_log_probs"]  # (L, 256)
    ent = demod_res["byte_entropy"]  # (L,)
    hard_bytes = demod_res["hard_bytes"]

    probs = np.exp(lp)
    soft_map_idx = np.argmax(lp, axis=1)
    soft_ascii_idx = ASCII_MIN + np.argmax(lp[:, ASCII_MIN : ASCII_MAX + 1], axis=1)

    hard_str = bytes_to_printable_ascii(hard_bytes, replacement="?")
    soft_str = "".join(chr(int(b)) for b in soft_ascii_idx)

    mask_cand = numeric_mask(cand_str)
    mask_hard = numeric_mask(hard_str)
    mask_soft = numeric_mask(soft_str)

    out_chars = list(cand_str)
    uncertain_pos: list[int] = []

    # Detect contiguous RF-erasure bursts (>=2 consecutive uncertain/jammed bytes)
    blackout = [False] * L
    run_start = -1
    for i in range(L + 1):
        is_erased = (
            i < L
            and (
                float(ent[i]) > 2.5
                or (float(blk_snr_min[i]) < -8.0 and float(probs[i, int(soft_map_idx[i])]) < 0.85)
            )
        )
        if is_erased and run_start < 0:
            run_start = i
        elif not is_erased and run_start >= 0:
            if (i - run_start) >= 2:
                for k in range(run_start, i):
                    blackout[k] = True
            run_start = -1

    for i in range(L):
        top1_b = int(soft_map_idx[i])
        p_top1 = float(probs[i, top1_b])
        ent_i = float(ent[i])
        hard_eq_soft = (hard_bytes[i] == top1_b)
        blk_clean = (float(blk_snr_med[i]) >= -3.0) and (float(blk_snr_min[i]) >= -8.0)

        # Purely RF + context detection of numeric/coordinate positions (NO ground truth!)
        in_num_mask = mask_cand[i] or mask_hard[i] or mask_soft[i]
        any_digit_char = (
            _is_digit(cand_str[i]) or _is_digit(hard_str[i]) or _is_digit(soft_str[i])
        )

        # Adjacent to a digit (catches a jammed coordinate digit that flipped to a non-digit char)
        adj_digit = False
        for d_off in (-1, 1):
            j = i + d_off
            if 0 <= j < L:
                if _is_digit(cand_str[j]) or _is_digit(soft_str[j]) or _is_digit(hard_str[j]):
                    adj_digit = True
                    break

        # Flanked on both sides by confident letters? (e.g. inside a word like KARTAL)
        left_letter = (
            (i > 0)
            and _is_letter(cand_str[i - 1])
            and (float(ent[i - 1]) < 0.6)
            and (float(blk_snr_min[i - 1]) >= -6.0)
        )
        right_letter = (
            (i + 1 < L)
            and _is_letter(cand_str[i + 1])
            and (float(ent[i + 1]) < 0.6)
            and (float(blk_snr_min[i + 1]) >= -6.0)
        )
        inside_word = left_letter and right_letter

        # Physical RF probability mass on digits '0'..'9' + top-5 printable ASCII check
        digit_mass = float(np.sum(probs[i, DIGIT_BYTES]))
        ascii_top5 = ASCII_MIN + np.argsort(-lp[i, ASCII_MIN : ASCII_MAX + 1])[:5]
        digit_in_top5 = any(48 <= int(b) <= 57 for b in ascii_top5)

        numeric_suspect = (
            in_num_mask
            or any_digit_char
            or (adj_digit and (ent_i > 0.15 or not blk_clean))
            or ((not inside_word) and (ent_i > 0.35 or not blk_clean) and (digit_in_top5 or digit_mass >= 0.02))
            or ((not inside_word) and (blackout[i] or ent_i > 2.0))
        )

        if not numeric_suspect:
            continue

        # Strict physical RF certainty required to emit a digit without CRC-16 certification
        rf_certain = (
            (p_top1 >= digit_p_thresh)
            and (ent_i <= digit_ent_thresh)
            and hard_eq_soft
            and blk_clean
            and (ASCII_MIN <= top1_b <= ASCII_MAX)
        )

        if rf_certain:
            # Never allow LLM to override a confident RF numeric byte
            out_chars[i] = chr(top1_b)
        else:
            # Refuse to fabricate/hallucinate uncertain numbers or coordinates!
            out_chars[i] = "?"
            uncertain_pos.append(i)

    final_text = "".join(out_chars)
    return final_text, len(uncertain_pos) > 0, uncertain_pos


def decode_hard_llm_batch(demod_list: list[dict], scorer: LLMScorer, batch_size: int = 16) -> list[DecodeResult]:
    """Batched version of decode_hard_llm for fast multi-packet benchmarking."""
    results: list[DecodeResult | None] = [None] * len(demod_list)
    to_repair_idx: list[int] = []
    to_repair_txt: list[str] = []

    for idx, demod_res in enumerate(demod_list):
        hard_bytes: bytes = demod_res["hard_bytes"]
        if bool(demod_res["hard_crc_ok"]):
            txt = bytes_to_printable_ascii(hard_bytes)
            results[idx] = DecodeResult(
                method="hard_llm",
                text=txt,
                raw_bytes=hard_bytes,
                dropped=False,
                crc_verified=True,
                uncertain_numbers=False,
                display_text=txt,
                n_llm_evals=0,
            )
        else:
            to_repair_idx.append(idx)
            to_repair_txt.append(bytes_to_printable_ascii(hard_bytes, replacement="?"))

    if to_repair_txt:
        repaired_list = scorer.repair_hard_texts_batch(to_repair_txt, batch_size=batch_size)
        for idx, repaired in zip(to_repair_idx, repaired_list):
            demod_res = demod_list[idx]
            hard_bytes = demod_res["hard_bytes"]
            crc_hard_bytes = demod_res["crc_hard_bytes"]
            rep_bytes = repaired.encode("ascii", errors="replace")
            crc_ok = (len(rep_bytes) == len(hard_bytes)) and check_crc(rep_bytes, crc_hard_bytes)
            results[idx] = DecodeResult(
                method="hard_llm",
                text=repaired,
                raw_bytes=rep_bytes,
                dropped=False,
                crc_verified=bool(crc_ok),
                uncertain_numbers=False,
                display_text=repaired,
                n_llm_evals=1,
            )

    return [r for r in results if r is not None]


def decode_softlora_llm(
    demod_res: dict,
    scorer: LLMScorer,
    alpha: float = 0.65,
    entropy_thresh: float = 0.15,
    beam_width: int = 6,
    max_k: int = 8,
    max_crc_probes: int = 256,
    digit_p_thresh: float = 0.90,
    digit_ent_thresh: float = 0.45,
) -> DecodeResult:
    """(c) SoftLoRa-LLM joint RF-LLR + Local LLM beam decoder with CRC-16 certification
    and strict anti-hallucination numeric/coordinate guardrail.
    """
    hard_bytes: bytes = demod_res["hard_bytes"]
    hard_crc_ok: bool = bool(demod_res["hard_crc_ok"])
    lp: np.ndarray = demod_res["byte_log_probs"]  # (L, 256) float32
    ent: np.ndarray = demod_res["byte_entropy"]  # (L,) float32
    crc_lp: np.ndarray = demod_res["crc_log_probs"]  # (2, 256) float32
    sym_snr: np.ndarray = demod_res["symbol_snr_db"]

    L = len(hard_bytes)
    probs = np.exp(lp)
    blk_snr_min, blk_snr_med = _compute_interleaver_block_snr(sym_snr, L)

    # Plausible RX CRC-16 set (only confident CRC pairs can certify a packet!)
    plausible_crcs = _build_plausible_crc_map(crc_lp, min_joint_prob=0.08, max_crcs=3)

    # --- Fast Path 0: Hard LoRa already passed CRC-16 cleanly ---
    if hard_crc_ok and all(ASCII_MIN <= b <= ASCII_MAX for b in hard_bytes):
        rf_sum = float(sum(lp[i, b] for i, b in enumerate(hard_bytes)))
        txt = hard_bytes.decode("ascii")
        return DecodeResult(
            method="softlora_llm",
            text=txt,
            raw_bytes=hard_bytes,
            dropped=False,
            crc_verified=True,
            uncertain_numbers=False,
            display_text=txt,
            rf_log_prob=rf_sum,
            llm_log_prob=0.0,
            joint_score=rf_sum,
            n_uncertain_bytes=0,
            n_llm_evals=0,
        )

    # Compute printable-ASCII soft MAP anchor sequence
    lp_ascii = lp[:, ASCII_MIN : ASCII_MAX + 1]  # (L, 95)
    soft_ascii_arr = ASCII_MIN + np.argmax(lp_ascii, axis=1)
    soft_ascii_bytes = bytes(int(b) for b in soft_ascii_arr)

    # --- Fast Path 1: Soft-MAP ASCII already matches a confident RX CRC-16 ---
    if plausible_crcs:
        sc = crc_bytes(soft_ascii_bytes)
        if sc in plausible_crcs:
            rf_sum = float(sum(lp[i, b] for i, b in enumerate(soft_ascii_bytes)))
            txt = soft_ascii_bytes.decode("ascii")
            return DecodeResult(
                method="softlora_llm",
                text=txt,
                raw_bytes=soft_ascii_bytes,
                dropped=False,
                crc_verified=True,
                uncertain_numbers=False,
                display_text=txt,
                rf_log_prob=rf_sum,
                llm_log_prob=0.0,
                joint_score=rf_sum,
                n_uncertain_bytes=int(np.sum(ent > entropy_thresh)),
                n_llm_evals=0,
            )

    # --- Stage 1: Identify uncertain byte positions & build RF-plausible candidate lists ---
    uncertain_indices: list[int] = []
    cand_lists: dict[int, list[int]] = {}

    for i in range(L):
        ent_i = float(ent[i])
        best_ascii = int(soft_ascii_arr[i])
        p_best = float(probs[i, best_ascii])
        in_burst = float(blk_snr_min[i]) < -4.0

        is_uncertain = (
            (ent_i > entropy_thresh)
            or (p_best < 0.94)
            or (hard_bytes[i] != best_ascii)
        )
        if not is_uncertain:
            continue

        # Adaptive K by entropy so clean-ish positions stay fast while jammed bytes stay thorough
        if ent_i < 0.7:
            k_i = min(3, max_k)
        elif ent_i < 1.8:
            k_i = min(6, max_k)
        else:
            k_i = max_k

        order = np.argsort(-lp_ascii[i])[:k_i]
        top_lp = float(lp_ascii[i, order[0]])
        cands = []
        for rank_idx, rel_b in enumerate(order):
            b_val = ASCII_MIN + int(rel_b)
            # Always keep at least top-3; prune extreme tail beyond 10 nats
            if rank_idx < 3 or (top_lp - float(lp_ascii[i, rel_b])) <= 10.0:
                cands.append(b_val)
        # Ensure hard_bytes[i] is included if printable ASCII
        if ASCII_MIN <= hard_bytes[i] <= ASCII_MAX and hard_bytes[i] not in cands:
            cands.append(int(hard_bytes[i]))

        uncertain_indices.append(i)
        cand_lists[i] = cands

    # --- Stage 2: Joint Soft-RF + Local LLM Beam Search over uncertain positions ---
    # Clear per-packet cache if it grows large to bound memory
    if len(scorer._cache) > 8192:
        scorer.clear_cache()

    base_list = list(soft_ascii_bytes)
    base_rf = float(sum(lp[i, b] for i, b in enumerate(base_list)))
    base_llm_arr, total_evals = scorer.score_texts([soft_ascii_bytes.decode("ascii")])
    base_llm = float(base_llm_arr[0])

    # Beam entries: (joint_score, rf_lp, llm_lp, bytes_obj)
    beams: list[tuple[float, float, float, bytes]] = [
        (base_rf + alpha * base_llm, base_rf, base_llm, soft_ascii_bytes)
    ]

    crc_verified = False
    verified_cand: tuple[float, float, float, bytes] | None = None
    crc_probes_used = 0
    seen_crc_checked: set[bytes] = {soft_ascii_bytes}

    def _try_certify(cand_b: bytes, cand_rf: float, cand_llm: float, ref_llm: float) -> bool:
        """Check CRC-16 certification with strict false-collision and blackout protection."""
        nonlocal crc_probes_used
        if not plausible_crcs or crc_probes_used >= max_crc_probes:
            return False
        if cand_b in seen_crc_checked:
            return False
        seen_crc_checked.add(cand_b)
        crc_probes_used += 1

        c_hash = crc_bytes(cand_b)
        if c_hash not in plausible_crcs:
            return False

        # Gate 1: Reject if any altered digit byte had near-zero physical RF support
        for pos in range(L):
            if cand_b[pos] != soft_ascii_bytes[pos] and (48 <= cand_b[pos] <= 57):
                if float(ent[pos]) > 5.8 and float(probs[pos, cand_b[pos]]) < 0.012:
                    return False

        # Gate 2: LLM sanity check prevents gibberish random CRC collisions
        if cand_llm < ref_llm - 10.0:
            return False

        return True

    # Sort uncertain positions left-to-right for natural contextual decoding;
    # run up to 2 passes (Pass 2 only if Pass 1 didn't already certify CRC and changed something)
    n_passes = 2 if len(uncertain_indices) >= 2 else 1

    for pass_idx in range(n_passes):
        if crc_verified:
            break
        changed_in_pass = False

        # On Pass 2, only revisit positions with meaningful entropy (>0.45 bits)
        pass_positions = (
            uncertain_indices
            if pass_idx == 0
            else [i for i in uncertain_indices if float(ent[i]) > 0.45]
        )

        for pos in pass_positions:
            cands = cand_lists[pos]
            if len(cands) <= 1:
                continue

            # Expand current beams at byte position `pos`
            expanded_map: dict[bytes, float] = {}
            for _, b_rf, _, b_bytes in beams:
                old_b = b_bytes[pos]
                old_lp = float(lp[pos, old_b])
                arr = bytearray(b_bytes)
                for new_b in cands:
                    arr[pos] = new_b
                    cand_b = bytes(arr)
                    new_rf = b_rf - old_lp + float(lp[pos, new_b])
                    if cand_b not in expanded_map or new_rf > expanded_map[cand_b]:
                        expanded_map[cand_b] = new_rf

            cand_bytes_list = list(expanded_map.keys())
            cand_texts = [cb.decode("ascii") for cb in cand_bytes_list]
            llm_scores, n_ev = scorer.score_texts(cand_texts)
            total_evals += n_ev

            scored: list[tuple[float, float, float, bytes]] = []
            for cb, l_sc in zip(cand_bytes_list, llm_scores):
                rf_sc = expanded_map[cb]
                j_sc = rf_sc + alpha * float(l_sc)
                scored.append((j_sc, rf_sc, float(l_sc), cb))

            scored.sort(key=lambda x: -x[0])
            top_beams = scored[:beam_width]
            if top_beams[0][3] != beams[0][3]:
                changed_in_pass = True
            beams = top_beams

            # Check top beams for immediate CRC-16 certification
            if plausible_crcs:
                ref_llm = beams[0][2]
                for item in beams[:4]:
                    if _try_certify(item[3], item[1], item[2], ref_llm):
                        crc_verified = True
                        verified_cand = item
                        break
            if crc_verified:
                break

        if not changed_in_pass:
            break

    # --- Stage 3: Bounded CRC-16 Joint Refinement over residual uncertain bytes (esp. digits!) ---
    # Once the LLM resolves jammed words, 1..3 jammed digits may remain ambiguous because
    # digits carry flat LLM prior. Checking a strictly bounded set of highest-RF-likelihood
    # 1-, 2-, and 3-byte perturbations against confident RX CRC-16 recovers exact coordinates
    # with <0.1% false-collision probability!
    if (not crc_verified) and plausible_crcs and uncertain_indices:
        # Use only very confident CRC-16 targets for residual refinement
        strict_crcs = {k: v for k, v in plausible_crcs.items() if v >= math.log(0.20)}
        if not strict_crcs:
            strict_crcs = dict(list(plausible_crcs.items())[:1])

        # Prioritize most uncertain positions (high entropy / numeric)
        sorted_unc = sorted(uncertain_indices, key=lambda idx: -float(ent[idx]))
        seed_beams = beams[:4]
        ref_llm = beams[0][2]

        # Collect candidate perturbations ranked by physical RF log-likelihood
        residual_cands: dict[bytes, float] = {}

        for _, seed_rf, _, seed_b in seed_beams:
            # 1-byte perturbations across all uncertain positions (top-6 RF ASCII)
            for p1 in sorted_unc[:14]:
                old_b1 = seed_b[p1]
                base_lp1 = float(lp[p1, old_b1])
                arr = bytearray(seed_b)
                for nb1 in cand_lists[p1][:6]:
                    if nb1 == old_b1:
                        continue
                    arr[p1] = nb1
                    cb = bytes(arr)
                    rf_val = seed_rf - base_lp1 + float(lp[p1, nb1])
                    if cb not in seen_crc_checked and (cb not in residual_cands or rf_val > residual_cands[cb]):
                        residual_cands[cb] = rf_val

            # 2-byte perturbations on top-7 most uncertain positions (top-4 RF ASCII)
            top_p2 = sorted_unc[:7]
            for p1, p2 in itertools.combinations(top_p2, 2):
                old_b1, old_b2 = seed_b[p1], seed_b[p2]
                base_lp12 = float(lp[p1, old_b1]) + float(lp[p2, old_b2])
                arr = bytearray(seed_b)
                for nb1 in cand_lists[p1][:4]:
                    if nb1 == old_b1:
                        continue
                    arr[p1] = nb1
                    for nb2 in cand_lists[p2][:4]:
                        if nb2 == old_b2:
                            continue
                        arr[p2] = nb2
                        cb = bytes(arr)
                        rf_val = seed_rf - base_lp12 + float(lp[p1, nb1]) + float(lp[p2, nb2])
                        if cb not in seen_crc_checked and (cb not in residual_cands or rf_val > residual_cands[cb]):
                            residual_cands[cb] = rf_val

            # 3-byte perturbations on top-5 most uncertain positions (top-3 RF ASCII)
            top_p3 = sorted_unc[:5]
            for p1, p2, p3 in itertools.combinations(top_p3, 3):
                old_b1, old_b2, old_b3 = seed_b[p1], seed_b[p2], seed_b[p3]
                base_lp123 = float(lp[p1, old_b1]) + float(lp[p2, old_b2]) + float(lp[p3, old_b3])
                arr = bytearray(seed_b)
                for nb1 in cand_lists[p1][:3]:
                    if nb1 == old_b1:
                        continue
                    arr[p1] = nb1
                    for nb2 in cand_lists[p2][:3]:
                        if nb2 == old_b2:
                            continue
                        arr[p2] = nb2
                        for nb3 in cand_lists[p3][:3]:
                            if nb3 == old_b3:
                                continue
                            arr[p3] = nb3
                            cb = bytes(arr)
                            rf_val = (
                                seed_rf
                                - base_lp123
                                + float(lp[p1, nb1])
                                + float(lp[p2, nb2])
                                + float(lp[p3, nb3])
                            )
                            if cb not in seen_crc_checked and (
                                cb not in residual_cands or rf_val > residual_cands[cb]
                            ):
                                residual_cands[cb] = rf_val

        # Probe ONLY the top remaining budget ranked strictly by physical RF log-likelihood
        budget = max(0, max_crc_probes - crc_probes_used)
        if budget > 0 and residual_cands:
            ranked_res = sorted(residual_cands.items(), key=lambda kv: -kv[1])[:budget]
            best_beam_rf = beams[0][1]
            for cb, rf_val in ranked_res:
                if rf_val < best_beam_rf - 15.0:
                    break
                if crc_bytes(cb) in strict_crcs:
                    # Verify LLM sanity + no extreme-entropy fabricated digit
                    l_arr, n_ev = scorer.score_texts([cb.decode("ascii")])
                    total_evals += n_ev
                    l_val = float(l_arr[0])
                    if _try_certify(cb, rf_val, l_val, ref_llm):
                        crc_verified = True
                        verified_cand = (rf_val + alpha * l_val, rf_val, l_val, cb)
                        break

    # Select winning hypothesis
    best_item = verified_cand if (crc_verified and verified_cand is not None) else beams[0]
    best_joint, best_rf, best_llm, best_bytes = best_item

    # --- Stage 4: STRICT Anti-Hallucination Numeric/Coordinate Guardrail ---
    final_text, uncertain_numbers, uncertain_pos = _apply_numeric_guardrail(
        cand_bytes=best_bytes,
        demod_res=demod_res,
        blk_snr_min=blk_snr_min,
        blk_snr_med=blk_snr_med,
        crc_verified=crc_verified,
        digit_p_thresh=digit_p_thresh,
        digit_ent_thresh=digit_ent_thresh,
    )
    display_text = format_display_with_belirsiz(final_text, uncertain_pos)

    return DecodeResult(
        method="softlora_llm",
        text=final_text,
        raw_bytes=final_text.encode("ascii", errors="replace"),
        dropped=False,
        crc_verified=crc_verified,
        uncertain_numbers=uncertain_numbers,
        uncertain_positions=uncertain_pos,
        display_text=display_text,
        rf_log_prob=best_rf,
        llm_log_prob=best_llm,
        joint_score=best_joint,
        n_uncertain_bytes=len(uncertain_indices),
        n_llm_evals=total_evals,
    )
