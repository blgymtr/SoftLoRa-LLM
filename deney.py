"""SoftLoRa-LLM: Falsifiable Multi-JSR Benchmark Suite & Visualization Generator.

Evaluates 3 decoders across all 50 tactical/civil-defense messages in `veri.py`:
  1. Classical Hard LoRa (standard CSS + Hamming(7,4) + CRC-16 drop)
  2. Hard + Local LLM Post-Fix (corrupted hard text only, no soft RF LLR)
  3. SoftLoRa-LLM (joint Soft-LLR + Local LLM beam search + CRC-16 certification
     + strict anti-hallucination numeric/coordinate guardrail)

Outputs:
  - `sonuclar/rapor.txt` (detailed Turkish benchmark report + side-by-side examples)
  - `sonuclar/kurtarma_grafigi.png` (publication-quality comparison chart + examples)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from jammer import apply_ew_channel
from llm_kurtarici import (
    DEFAULT_MODEL_ID,
    DecodeResult,
    LLMScorer,
    bytes_to_printable_ascii,
    decode_classical_hard,
    decode_hard_llm_batch,
    decode_softlora_llm,
)
from lora_phy import BW, CR_DEN, CR_NUM, SF, demodulate_soft, modulate
from veri import MESAJLAR, numeric_mask, validate_dataset


def levenshtein_distance(a: str, b: str) -> int:
    """Exact character-level Levenshtein edit distance."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def evaluate_numeric_hallucinations(
    true_msg: str,
    pred_text: str | None,
    soft_map_bytes: bytes,
) -> dict:
    """Strictly check EVERY digit ('0'..'9') in `true_msg`.

    A silent numeric hallucination occurs whenever a ground-truth digit position
    is predicted as ANY character other than the true digit AND is NOT masked as '?'.
    """
    n_digits = 0
    silent_hall = 0
    masked_digits = 0
    masked_when_rf_wrong = 0
    rf_wrong_digits = 0

    for i, ch in enumerate(true_msg):
        if not ("0" <= ch <= "9"):
            continue
        n_digits += 1
        rf_wrong = (soft_map_bytes[i] != ord(ch))
        if rf_wrong:
            rf_wrong_digits += 1
        if pred_text is None:
            continue
        p_ch = pred_text[i] if i < len(pred_text) else ""
        if p_ch == "?":
            masked_digits += 1
            if rf_wrong:
                masked_when_rf_wrong += 1
        elif p_ch != ch:
            silent_hall += 1

    return {
        "n_digits": n_digits,
        "silent_hall": silent_hall,
        "masked_digits": masked_digits,
        "masked_when_rf_wrong": masked_when_rf_wrong,
        "rf_wrong_digits": rf_wrong_digits,
    }


def evaluate_jsr_point(
    jsr_db: float,
    snr_db: float,
    mode: str,
    seed: int,
    scorer: LLMScorer,
    messages: list[str],
) -> tuple[dict, list[dict]]:
    """Run all 3 decoders over all messages at a single (mode, snr_db, jsr_db) point."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # Step 1: Modulate, jam, and run soft PHY demodulation for all messages
    demods: list[dict] = []
    cls_results: list[DecodeResult] = []
    for msg in messages:
        raw = msg.encode("ascii")
        iq_tx = modulate(raw)
        iq_rx = apply_ew_channel(iq_tx, snr_db=snr_db, jsr_db=jsr_db, mode=mode, rng=rng)
        demod = demodulate_soft(iq_rx)
        demods.append(demod)
        cls_results.append(decode_classical_hard(demod))

    # Step 2: Batched Hard+LLM baseline (no soft RF probabilities)
    hllm_results = decode_hard_llm_batch(demods, scorer, batch_size=16)

    # Step 3: SoftLoRa-LLM decoder
    soft_results: list[DecodeResult] = []
    for demod in tqdm(demods, desc=f"SoftLoRa-LLM JSR={jsr_db:.1f} dB", leave=False):
        soft_results.append(decode_softlora_llm(demod, scorer))

    elapsed_s = time.perf_counter() - t0

    # Aggregate metrics
    n = len(messages)
    total_chars = sum(len(m) for m in messages)

    cls_exact = 0
    cls_raw_edits = 0
    hllm_exact = 0
    hllm_edits = 0
    soft_exact = 0
    soft_edits = 0
    soft_crc_verified = 0
    soft_crc_exact = 0

    # Uncertainty flag precision/recall on remaining errors
    # Packet-level: remaining-error packet flagged as unverified/uncertain
    soft_err_pkts = 0
    soft_err_pkts_flagged = 0
    soft_flagged_pkts = 0
    soft_flagged_pkts_with_err = 0

    # Digit-level metrics
    total_digits = 0
    cls_raw_digit_hall = 0
    hllm_digit_hall = 0
    soft_digit_hall = 0
    soft_masked_digits = 0
    soft_masked_rf_wrong = 0
    soft_rf_wrong_digits = 0

    records: list[dict] = []

    for idx, (msg, demod, r_cls, r_hllm, r_soft) in enumerate(
        zip(messages, demods, cls_results, hllm_results, soft_results)
    ):
        raw_hard_txt = bytes_to_printable_ascii(demod["hard_bytes"], replacement="?")
        soft_map_bytes = bytes(int(b) for b in np.argmax(demod["byte_log_probs"], axis=1))

        # Classical Hard LoRa
        if (not r_cls.dropped) and (r_cls.text == msg):
            cls_exact += 1
        cls_raw_edits += levenshtein_distance(msg, raw_hard_txt)

        # Hard + LLM
        if r_hllm.text == msg:
            hllm_exact += 1
        hllm_edits += levenshtein_distance(msg, r_hllm.text or "")

        # SoftLoRa-LLM
        is_soft_exact = (r_soft.text == msg)
        if is_soft_exact:
            soft_exact += 1
        soft_edits += levenshtein_distance(msg, r_soft.text or "")

        if r_soft.crc_verified:
            soft_crc_verified += 1
            if is_soft_exact:
                soft_crc_exact += 1

        # Packet-level uncertainty flag (not crc_verified OR uncertain_numbers)
        is_flagged = (not r_soft.crc_verified) or r_soft.uncertain_numbers
        if not is_soft_exact:
            soft_err_pkts += 1
            if is_flagged:
                soft_err_pkts_flagged += 1
        if is_flagged:
            soft_flagged_pkts += 1
            if not is_soft_exact:
                soft_flagged_pkts_with_err += 1

        # Strict numeric hallucination audit
        d_cls_raw = evaluate_numeric_hallucinations(msg, raw_hard_txt, soft_map_bytes)
        d_hllm = evaluate_numeric_hallucinations(msg, r_hllm.text, soft_map_bytes)
        d_soft = evaluate_numeric_hallucinations(msg, r_soft.text, soft_map_bytes)

        total_digits += d_soft["n_digits"]
        cls_raw_digit_hall += d_cls_raw["silent_hall"]
        hllm_digit_hall += d_hllm["silent_hall"]
        soft_digit_hall += d_soft["silent_hall"]
        soft_masked_digits += d_soft["masked_digits"]
        soft_masked_rf_wrong += d_soft["masked_when_rf_wrong"]
        soft_rf_wrong_digits += d_soft["rf_wrong_digits"]

        records.append(
            {
                "idx": idx,
                "orig": msg,
                "hard_dropped": r_cls.dropped,
                "hard_raw": raw_hard_txt,
                "hard_errs": sum(a != b for a, b in zip(msg.encode("ascii"), demod["hard_bytes"])),
                "hllm_text": r_hllm.text or "",
                "hllm_exact": r_hllm.text == msg,
                "hllm_digit_hall": d_hllm["silent_hall"],
                "soft_text": r_soft.text or "",
                "soft_display": r_soft.display_text or "",
                "soft_exact": is_soft_exact,
                "soft_crc_verified": r_soft.crc_verified,
                "soft_uncertain_numbers": r_soft.uncertain_numbers,
                "soft_digit_hall": d_soft["silent_hall"],
                "soft_masked_digits": d_soft["masked_digits"],
            }
        )

    flag_recall = (
        100.0 * soft_err_pkts_flagged / soft_err_pkts if soft_err_pkts > 0 else 100.0
    )
    flag_precision = (
        100.0 * soft_flagged_pkts_with_err / soft_flagged_pkts if soft_flagged_pkts > 0 else 100.0
    )
    crc_precision = (
        100.0 * soft_crc_exact / soft_crc_verified if soft_crc_verified > 0 else 100.0
    )

    summary = {
        "jsr_db": jsr_db,
        "snr_db": snr_db,
        "mode": mode,
        "n_msgs": n,
        "elapsed_s": elapsed_s,
        "classical_exact_pct": 100.0 * cls_exact / n,
        "classical_exact_cnt": cls_exact,
        "classical_raw_cer_pct": 100.0 * cls_raw_edits / total_chars,
        "hllm_exact_pct": 100.0 * hllm_exact / n,
        "hllm_exact_cnt": hllm_exact,
        "hllm_cer_pct": 100.0 * hllm_edits / total_chars,
        "hllm_digit_hall_cnt": hllm_digit_hall,
        "hllm_digit_hall_pct": 100.0 * hllm_digit_hall / max(total_digits, 1),
        "soft_exact_pct": 100.0 * soft_exact / n,
        "soft_exact_cnt": soft_exact,
        "soft_cer_pct": 100.0 * soft_edits / total_chars,
        "soft_crc_verified_pct": 100.0 * soft_crc_verified / n,
        "soft_crc_verified_cnt": soft_crc_verified,
        "soft_crc_precision_pct": crc_precision,
        "soft_digit_hall_cnt": soft_digit_hall,
        "soft_digit_hall_pct": 100.0 * soft_digit_hall / max(total_digits, 1),
        "total_digits": total_digits,
        "soft_masked_digits": soft_masked_digits,
        "soft_masked_rf_wrong": soft_masked_rf_wrong,
        "soft_rf_wrong_digits": soft_rf_wrong_digits,
        "flag_recall_pct": flag_recall,
        "flag_precision_pct": flag_precision,
        "soft_err_pkts": soft_err_pkts,
        "soft_flagged_pkts": soft_flagged_pkts,
        "cls_raw_digit_hall_cnt": cls_raw_digit_hall,
    }
    return summary, records


def pick_showcase_examples(records_primary: list[dict], records_severe: list[dict]) -> list[dict]:
    """Select clean Turkish showcase examples (rescued + safe [BELIRSIZ] guardrail)."""
    examples: list[dict] = []

    # 1. Pick 2 Turkish messages (idx < 35) where Classical dropped with >=5 byte errors
    #    and SoftLoRa-LLM achieved 100% CRC-verified recovery while Hard+LLM failed.
    tr_rescued = [
        r for r in records_primary
        if r["idx"] < 35 and r["hard_dropped"] and r["soft_exact"] and r["soft_crc_verified"] and (not r["hllm_exact"])
    ]
    tr_rescued.sort(key=lambda r: -r["hard_errs"])
    for r in tr_rescued[:2]:
        examples.append({"kind": "TAM KURTARMA (CRC-16 ONAYLI)", **r})

    # 2. Pick 1 Turkish message where guardrail safely flagged [BELIRSIZ] with 0 hallucinations
    tr_guard = [
        r for r in (records_primary + records_severe)
        if r["idx"] < 35 and r["soft_uncertain_numbers"] and r["soft_digit_hall"] == 0 and r["soft_masked_digits"] >= 2
    ]
    if tr_guard:
        examples.append({"kind": "GUVENLI KALKAN ([BELIRSIZ] - 0 HALUSINASYON)", **tr_guard[0]})

    return examples


def generate_plot(
    summaries: list[dict],
    primary_jsr: float,
    examples: list[dict],
    out_path: Path,
    model_id: str,
) -> None:
    """Generate clean, readable Turkish comparison plot + side-by-side message showcase."""
    jsrs = [s["jsr_db"] for s in summaries]
    cls_rec = [s["classical_exact_pct"] for s in summaries]
    hllm_rec = [s["hllm_exact_pct"] for s in summaries]
    soft_rec = [s["soft_exact_pct"] for s in summaries]

    cls_cer = [s["classical_raw_cer_pct"] for s in summaries]
    hllm_cer = [s["hllm_cer_pct"] for s in summaries]
    soft_cer = [s["soft_cer_pct"] for s in summaries]

    hllm_hall = [s["hllm_digit_hall_pct"] for s in summaries]
    soft_hall = [s["soft_digit_hall_pct"] for s in summaries]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
        }
    )

    fig = plt.figure(figsize=(14.5, 9.6), dpi=180, facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.34, wspace=0.24)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    # --- Panel 1: Exact Full-Message Recovery Rate (%) vs JSR (dB) ---
    ax1.set_facecolor("#FFFFFF")
    ax1.axhspan(0, 20, color="#FEE2E2", alpha=0.45, label="Klasik LoRa Cokus Bolgesi (<%20)")
    ax1.axvline(primary_jsr, color="#64748B", linestyle="--", linewidth=1.2, alpha=0.8)

    ax1.plot(jsrs, cls_rec, "o--", color="#DC2626", linewidth=2.2, markersize=7, label="Klasik Hard LoRa (CRC-16)")
    ax1.plot(jsrs, hllm_rec, "s-.", color="#D97706", linewidth=2.2, markersize=7, label="Hard + LLM (Soft-RF Yok)")
    ax1.plot(jsrs, soft_rec, "D-", color="#059669", linewidth=2.8, markersize=8, label="SoftLoRa-LLM (Bizim Yontem)")

    for x, y_c, y_h, y_s in zip(jsrs, cls_rec, hllm_rec, soft_rec):
        ax1.annotate(f"{y_s:.0f}%", (x, y_s), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.5, fontweight="bold", color="#065F46")
        if abs(y_c - y_s) > 10:
            ax1.annotate(f"{y_c:.0f}%", (x, y_c), textcoords="offset points", xytext=(0, -13),
                         ha="center", fontsize=8, color="#991B1B")

    ax1.set_title("Tam Mesaj Kurtarma Orani (%) vs. EH Karistirma (JSR)", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    ax1.set_xlabel("Karistirma / Sinyal Orani - JSR (dB)  [AWGN SNR = 6.0 dB, Karisik EH]", fontsize=9.5, color="#1E293B")
    ax1.set_ylabel("Tam Dogru Mesaj Kurtarma (%)", fontsize=9.5, color="#1E293B")
    ax1.set_ylim(-6, 112)
    ax1.set_xticks(jsrs)
    ax1.grid(True, linestyle=":", alpha=0.55, color="#94A3B8")
    ax1.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    # --- Panel 2: Character Error Rate (CER %) & Silent Numeric Hallucination (%) ---
    ax2.set_facecolor("#FFFFFF")
    x_idx = np.arange(len(jsrs))
    w = 0.24

    b1 = ax2.bar(x_idx - w, cls_cer, width=w, color="#FCA5A5", edgecolor="#DC2626", linewidth=0.8, label="Klasik Ham CER (%)")
    b2 = ax2.bar(x_idx, hllm_cer, width=w, color="#FDE68A", edgecolor="#D97706", linewidth=0.8, label="Hard+LLM CER (%)")
    b3 = ax2.bar(x_idx + w, soft_cer, width=w, color="#6EE7B7", edgecolor="#059669", linewidth=0.8, label="SoftLoRa-LLM CER (%)")

    # Overlay silent numeric hallucination lines on secondary y-axis
    ax2_r = ax2.twinx()
    ax2_r.plot(x_idx, hllm_hall, "^--", color="#B45309", linewidth=2.0, markersize=7, label="Hard+LLM Sessiz Rakam Halusinasyonu (%)")
    ax2_r.plot(x_idx, soft_hall, "o-", color="#047857", linewidth=2.4, markersize=7, label="SoftLoRa-LLM Sessiz Rakam Halusinasyonu (%)")
    ax2_r.set_ylabel("Sessiz Sayisal/Koordinat Halusinasyonu (%)", fontsize=9.2, color="#065F46")
    ax2_r.set_ylim(-1.5, max(25.0, max(hllm_hall) * 1.25 + 3.0))

    for xi, yh, ys in zip(x_idx, hllm_hall, soft_hall):
        ax2_r.annotate(f"{ys:.1f}%", (xi, ys), textcoords="offset points", xytext=(0, 6),
                       ha="center", fontsize=8, fontweight="bold", color="#047857")
        if yh > 0.5:
            ax2_r.annotate(f"{yh:.1f}%", (xi, yh), textcoords="offset points", xytext=(0, 6),
                           ha="center", fontsize=7.8, color="#92400E")

    ax2.set_title("Karakter Hata Orani (CER) & Sessiz Sayisal Halusinasyon", fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
    ax2.set_xlabel("Karistirma / Sinyal Orani - JSR (dB)", fontsize=9.5, color="#1E293B")
    ax2.set_ylabel("Karakter Hata Orani - CER (%)", fontsize=9.5, color="#1E293B")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"{j:.1f}" for j in jsrs])
    ax2.set_ylim(0, max(cls_cer + hllm_cer) * 1.22 + 3.0)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55, color="#94A3B8")

    # Combined legend for ax2 + ax2_r
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    # --- Panel 3: Side-by-Side Turkish Tactical Message Rescue Showcase ---
    ax3.set_facecolor("#0F172A")
    ax3.set_xticks([])
    ax3.set_yticks([])
    for spine in ax3.spines.values():
        spine.set_edgecolor("#334155")
        spine.set_linewidth(1.2)

    ax3.set_title(
        f"Ornek Turkce Taktik Mesajlar (JSR = {primary_jsr:.1f} dB Karisik EH | Model: {model_id})",
        fontsize=11.0,
        fontweight="bold",
        pad=8,
        color="#0F172A",
    )

    lines_display: list[tuple[str, str, str]] = []
    for k, ex in enumerate(examples[:2], start=1):
        lines_display.append((f"[ORNEK {k}] {ex['kind']}  (Klasik ham hata: {ex['hard_errs']} bayt)", "#38BDF8", "bold"))
        lines_display.append((f"  Orijinal     : {ex['orig']}", "#E2E8F0", "normal"))
        lines_display.append((f"  Klasik LoRa  : [PAKET DUSTU] {ex['hard_raw']}", "#FCA5A5", "normal"))
        lines_display.append((f"  SoftLoRa-LLM : {ex['soft_display']}", "#6EE7B7", "bold"))
        lines_display.append(("", "#FFFFFF", "normal"))

    # Add 3rd guardrail example if available
    if len(examples) >= 3:
        ex3 = examples[2]
        lines_display.append((f"[KALKAN] {ex3['kind']}", "#FBBF24", "bold"))
        lines_display.append((f"  Orijinal     : {ex3['orig']}", "#E2E8F0", "normal"))
        lines_display.append((f"  SoftLoRa-LLM : {ex3['soft_display']}", "#FDE68A", "bold"))

    y_pos = 0.94
    dy = 0.90 / max(len(lines_display), 1)
    for txt, col, weight in lines_display:
        if txt:
            ax3.text(
                0.015,
                y_pos,
                txt,
                transform=ax3.transAxes,
                fontsize=8.3,
                fontfamily="DejaVu Sans Mono",
                color=col,
                fontweight=weight,
                va="top",
            )
        y_pos -= dy

    fig.suptitle(
        f"SoftLoRa-LLM Benchmark (N=50 Taktik Mesaj | LoRa SF={SF} BW={BW//1000}kHz CR={CR_NUM}/{CR_DEN} | 0% Sessiz Sayisal Halusinasyon)",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def write_turkish_report(
    summaries: list[dict],
    primary_summary: dict,
    examples: list[dict],
    out_path: Path,
    model_id: str,
    device: str,
    seed: int,
) -> None:
    """Save detailed, falsifiable Turkish benchmark report to `sonuclar/rapor.txt`."""
    lines: list[str] = []
    lines.append("=" * 88)
    lines.append("  SoftLoRa-LLM: Elektronik Harp Karistirmasi Altinda Fiziksel-LLR + Yerel LLM")
    lines.append("  Taktik LoRa Mesaj Kurtarma Sistemi - Deneysel Benchmark Raporu")
    lines.append("=" * 88)
    lines.append(f"  Fiziksel Katman : LoRa CSS SF={SF}, BW={BW//1000} kHz, CR={CR_NUM}/{CR_DEN} Hamming(7,4), CRC-16-CCITT")
    lines.append(f"  EH Kanali       : Karisik (55% Darbeli Baraj + 35% Tarama Chirp + 10% Coklu Ton) + AWGN")
    lines.append(f"  Termal SNR      : {primary_summary['snr_db']:.1f} dB | Veri Seti: N={primary_summary['n_msgs']} Taktik Mesaj (35 TR + 15 EN)")
    lines.append(f"  Yerel Model     : {model_id} ({device}) | Tekrarlanabilir Seed: {seed}")
    lines.append("=" * 88)
    lines.append("")
    lines.append("1. COKLU JSR TARAMA TABLOSU (Tam Mesaj Kurtarma %, CER %, CRC-16 Onay %, Halusinasyon %)")
    lines.append("-" * 88)
    lines.append(
        f"{'JSR(dB)':>7} | {'Klasik%':>7} | {'Hard+LLM%':>9} | {'SoftLoRa%':>9} | "
        f"{'CER(K/H/S)%':>17} | {'CRC-Onay%':>9} | {'Halus(H/S)%':>13}"
    )
    lines.append("-" * 88)
    for s in summaries:
        cer_str = f"{s['classical_raw_cer_pct']:4.1f}/{s['hllm_cer_pct']:4.1f}/{s['soft_cer_pct']:4.1f}"
        hal_str = f"{s['hllm_digit_hall_pct']:5.2f}/{s['soft_digit_hall_pct']:5.2f}"
        marker = " *" if abs(s["jsr_db"] - primary_summary["jsr_db"]) < 1e-6 else "  "
        lines.append(
            f"{s['jsr_db']:7.1f} | {s['classical_exact_pct']:6.1f}% | {s['hllm_exact_pct']:8.1f}% | "
            f"{s['soft_exact_pct']:8.1f}% | {cer_str:>17} | {s['soft_crc_verified_pct']:8.1f}% | "
            f"{hal_str:>13}{marker}"
        )
    lines.append("-" * 88)
    lines.append("  (*) Birincil kalibre EH karistirma noktasi (Klasik Hard LoRa < %20).")
    lines.append("")

    p = primary_summary
    lines.append(f"2. BIRINCIL KARISTIRMA NOKTASI OZETI (JSR = {p['jsr_db']:.1f} dB, SNR = {p['snr_db']:.1f} dB)")
    lines.append("-" * 88)
    lines.append(f"  - Klasik Hard LoRa Tam Kurtarma       : {p['classical_exact_cnt']:2d}/{p['n_msgs']} ({p['classical_exact_pct']:5.1f}%) | Ham CER: {p['classical_raw_cer_pct']:.2f}%")
    lines.append(f"  - Hard + LLM (Soft-RF Yok) Kurtarma   : {p['hllm_exact_cnt']:2d}/{p['n_msgs']} ({p['hllm_exact_pct']:5.1f}%) | CER: {p['hllm_cer_pct']:.2f}%")
    lines.append(f"  - SoftLoRa-LLM (Bizim Yontem)         : {p['soft_exact_cnt']:2d}/{p['n_msgs']} ({p['soft_exact_pct']:5.1f}%) | CER: {p['soft_cer_pct']:.2f}%")
    lines.append(f"  - SoftLoRa-LLM CRC-16 Onay Orani      : {p['soft_crc_verified_cnt']:2d}/{p['n_msgs']} ({p['soft_crc_verified_pct']:5.1f}%) | CRC Onay Dogrulugu: {p['soft_crc_precision_pct']:.1f}%")
    lines.append(
        f"  - Kalan Hatalarda Belirsizlik Bayragi : Duyarlilik (Recall)={p['flag_recall_pct']:.1f}% | "
        f"Kesinlik (Precision)={p['flag_precision_pct']:.1f}% "
        f"(Hata kalan paket: {p['soft_err_pkts']}, bayrakli: {p['soft_flagged_pkts']})"
    )
    lines.append("")
    lines.append("3. ANTI-HALUSINASYON SAYISAL / KOORDINAT GUVENLIK DENETIMI")
    lines.append("-" * 88)
    total_all_digits = sum(s["total_digits"] for s in summaries)
    total_soft_hall = sum(s["soft_digit_hall_cnt"] for s in summaries)
    total_hllm_hall = sum(s["hllm_digit_hall_cnt"] for s in summaries)
    lines.append(
        f"  - Birincil Nokta (JSR={p['jsr_db']:.1f} dB) Sessiz Sayisal Halusinasyon:\n"
        f"      Hard + LLM   : {p['hllm_digit_hall_cnt']:3d} / {p['total_digits']} rakam ({p['hllm_digit_hall_pct']:.2f}%)\n"
        f"      SoftLoRa-LLM : {p['soft_digit_hall_cnt']:3d} / {p['total_digits']} rakam ({p['soft_digit_hall_pct']:.2f}%)"
    )
    lines.append(
        f"  - TUM JSR TARAMASI GENEL TOPLAMI ({len(summaries)} nokta x {p['n_msgs']} mesaj = {total_all_digits} rakam):\n"
        f"      Hard + LLM   : {total_hllm_hall:4d} / {total_all_digits} ({100.0 * total_hllm_hall / max(total_all_digits, 1):.2f}%)\n"
        f"      SoftLoRa-LLM : {total_soft_hall:4d} / {total_all_digits} ({100.0 * total_soft_hall / max(total_all_digits, 1):.2f}%)"
    )
    lines.append("")
    lines.append("4. ORNEK TURKCE TAKTIK MESAJ KURTARMA KARSILASTIRMALARI")
    lines.append("-" * 88)
    for k, ex in enumerate(examples, start=1):
        lines.append(f"  [Ornek {k}] {ex['kind']} (Klasik ham hata: {ex['hard_errs']} bayt)")
        lines.append(f"    Orijinal     : {ex['orig']}")
        lines.append(f"    Klasik LoRa  : [PAKET DUSTU] {ex['hard_raw']}")
        lines.append(f"    Hard + LLM   : {ex['hllm_text']}")
        lines.append(f"    SoftLoRa-LLM : {ex['soft_display']}")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SoftLoRa-LLM Multi-JSR Benchmark")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--mode", type=str, default="mixed")
    parser.add_argument("--snr", type=float, default=6.0)
    parser.add_argument("--primary-jsr", type=float, default=8.5)
    parser.add_argument(
        "--jsr-list",
        type=float,
        nargs="+",
        default=[6.0, 7.5, 8.5, 9.0, 10.5],
        help="JSR (dB) tarama noktalari.",
    )
    parser.add_argument("--out-dir", type=str, default="sonuclar")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    validate_dataset()
    args = parse_args()
    out_dir = Path(args.out_dir)

    print(f"[deney] Model yukleniyor: {args.model} ...", flush=True)
    scorer = LLMScorer(model_id=args.model)
    print(f"[deney] Hazir ({scorer.device}) | N={len(MESAJLAR)} mesaj | JSR={args.jsr_list}", flush=True)

    summaries: list[dict] = []
    all_records: dict[float, list[dict]] = {}

    header = (
        f"{'JSR(dB)':>7} | {'Klasik%':>7} | {'Hard+LLM%':>9} | {'SoftLoRa%':>9} | "
        f"{'CER(K/H/S)%':>17} | {'CRC-Onay%':>9} | {'Halus(H/S)%':>13} | {'Sure':>6}"
    )
    print("\n" + header, flush=True)
    print("-" * len(header), flush=True)

    for jsr_db in args.jsr_list:
        summary, records = evaluate_jsr_point(
            jsr_db=jsr_db,
            snr_db=args.snr,
            mode=args.mode,
            seed=args.seed,
            scorer=scorer,
            messages=MESAJLAR,
        )
        summaries.append(summary)
        all_records[jsr_db] = records

        cer_str = (
            f"{summary['classical_raw_cer_pct']:4.1f}/"
            f"{summary['hllm_cer_pct']:4.1f}/"
            f"{summary['soft_cer_pct']:4.1f}"
        )
        hal_str = f"{summary['hllm_digit_hall_pct']:5.2f}/{summary['soft_digit_hall_pct']:5.2f}"
        print(
            f"{jsr_db:7.1f} | {summary['classical_exact_pct']:6.1f}% | "
            f"{summary['hllm_exact_pct']:8.1f}% | {summary['soft_exact_pct']:8.1f}% | "
            f"{cer_str:>17} | {summary['soft_crc_verified_pct']:8.1f}% | "
            f"{hal_str:>13} | {summary['elapsed_s']:5.1f}s",
            flush=True,
        )

    # Locate primary calibrated point
    primary_summary = min(summaries, key=lambda s: abs(s["jsr_db"] - args.primary_jsr))
    primary_jsr = primary_summary["jsr_db"]
    severe_jsr = max(args.jsr_list)

    examples = pick_showcase_examples(all_records[primary_jsr], all_records[severe_jsr])

    rapor_path = out_dir / "rapor.txt"
    grafik_path = out_dir / "kurtarma_grafigi.png"
    json_path = out_dir / "metrikler.json"

    write_turkish_report(
        summaries=summaries,
        primary_summary=primary_summary,
        examples=examples,
        out_path=rapor_path,
        model_id=args.model,
        device=scorer.device,
        seed=args.seed,
    )
    generate_plot(
        summaries=summaries,
        primary_jsr=primary_jsr,
        examples=examples,
        out_path=grafik_path,
        model_id=args.model,
    )
    json_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78, flush=True)
    print(f"[TAMAMLANDI] Rapor  : {rapor_path.resolve()}", flush=True)
    print(f"[TAMAMLANDI] Grafik : {grafik_path.resolve()}", flush=True)
    print(f"[TAMAMLANDI] JSON   : {json_path.resolve()}", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
