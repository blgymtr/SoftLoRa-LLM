"""SoftLoRa-LLM: Interaktif Elektronik Harp (EH) Karistirma & Kurtarma Demosu.

Kullanim:
    python demo.py
    python demo.py --mesaj "BOLGE KARTAL 39.9208K 32.8541D IKI IHA YAKLASIYOR DESTEK LAZIM" --jsr 9
    python demo.py --mesaj "SEKTOR ALFA 37.0662K 37.3833D SAAT 14:35 4 EKIP YONLENDIRILDI" --jsr 8.5 --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import sys
import time
import unicodedata

import numpy as np

from jammer import apply_ew_channel
from llm_kurtarici import (
    DEFAULT_MODEL_ID,
    LLMScorer,
    bytes_to_printable_ascii,
    decode_classical_hard,
    decode_hard_llm,
    decode_softlora_llm,
)
from lora_phy import BW, CR_DEN, CR_NUM, SF, demodulate_soft, modulate

# Turkish-to-ASCII transliteration map so interactive user input never crashes ASCII LoRa frames
_TR_ASCII_MAP = str.maketrans(
    {
        "Ç": "C",
        "ç": "c",
        "Ğ": "G",
        "ğ": "g",
        "İ": "I",
        "ı": "i",
        "Ö": "O",
        "ö": "o",
        "Ş": "S",
        "ş": "s",
        "Ü": "U",
        "ü": "u",
    }
)


def sanitize_ascii(text: str) -> str:
    """Convert Turkish diacritics cleanly to LoRa-safe printable ASCII."""
    mapped = text.translate(_TR_ASCII_MAP)
    norm = unicodedata.normalize("NFKD", mapped).encode("ascii", "ignore").decode("ascii")
    cleaned = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in norm)
    return " ".join(cleaned.split()).strip()


def highlight_diff(orig: str, cand: str | None) -> str:
    """Return simple ASCII diff indicator line showing matched vs mismatched/masked bytes."""
    if cand is None:
        return "(PAKET DUSTU - CRC-16 HATASI)"
    n = max(len(orig), len(cand))
    marks = []
    for i in range(n):
        c_o = orig[i] if i < len(orig) else ""
        c_c = cand[i] if i < len(cand) else ""
        if c_c == "?":
            marks.append("?")
        elif c_o == c_c:
            marks.append(".")
        else:
            marks.append("^")
    return "".join(marks)


def run_single_demo(
    mesaj: str,
    snr_db: float,
    jsr_db: float,
    mode: str,
    seed: int,
    scorer: LLMScorer,
    show_hard_llm: bool = True,
) -> None:
    clean_msg = sanitize_ascii(mesaj)
    if not clean_msg:
        print("[HATA] Gecerli bir ASCII mesaj girilmedi.")
        return

    raw = clean_msg.encode("ascii")
    iq_tx = modulate(raw)
    rng = np.random.default_rng(seed)
    iq_rx = apply_ew_channel(iq_tx, snr_db=snr_db, jsr_db=jsr_db, mode=mode, rng=rng)

    t0 = time.perf_counter()
    demod = demodulate_soft(iq_rx)
    t_phy = (time.perf_counter() - t0) * 1000.0

    r_cls = decode_classical_hard(demod)
    raw_hard_txt = bytes_to_printable_ascii(demod["hard_bytes"], replacement="?")
    hard_errs = sum(a != b for a, b in zip(raw, demod["hard_bytes"]))

    r_hllm = decode_hard_llm(demod, scorer) if show_hard_llm else None

    t1 = time.perf_counter()
    r_soft = decode_softlora_llm(demod, scorer)
    t_soft = (time.perf_counter() - t1) * 1000.0

    soft_errs = (
        sum(a != b for a, b in zip(clean_msg, r_soft.text))
        if (r_soft.text is not None and len(r_soft.text) == len(clean_msg))
        else len(clean_msg)
    )
    exact_ok = (r_soft.text == clean_msg)

    sep = "=" * 78
    print(f"\n{sep}")
    print("  SoftLoRa-LLM | Elektronik Harp (EH) Karistirma Altinda LoRa Kurtarma Demosu")
    print(sep)
    print(
        f"  Fiziksel Katman : LoRa CSS SF={SF}, BW={BW // 1000} kHz, CR={CR_NUM}/{CR_DEN}, "
        f"CRC-16-CCITT ({len(raw)} bayt, {len(iq_tx)} IQ ornek)"
    )
    print(
        f"  EH Kanali       : Mod={mode} | AWGN SNR={snr_db:.1f} dB | "
        f"Karistirma JSR={jsr_db:.1f} dB | Seed={seed}"
    )
    print(
        f"  Model & Donanim : {scorer.model_id} ({scorer.device}) | "
        f"PHY={t_phy:.1f} ms | SoftLoRa-LLM={t_soft:.0f} ms"
    )
    print("-" * 78)

    print(f"  [1] ORIJINAL MESAJ ({len(clean_msg)} karakter):")
    print(f"      {clean_msg}")
    print()

    print(f"  [2] KLASIK LORA CIKTISI (Ham hata: {hard_errs}/{len(raw)} bayt):")
    if r_cls.dropped:
        print("      DURUM : PAKET DUSTU (CRC-16 DOGRULAMASI BASARISIZ!)")
        print(f"      Ham   : {raw_hard_txt}")
        print(f"      Fark  : {highlight_diff(clean_msg, raw_hard_txt)}")
    else:
        print("      DURUM : BASARILI (CRC-16 GECTI)")
        print(f"      Cikti : {r_cls.text}")
    print()

    if r_hllm is not None:
        hllm_status = "CRC-16 DOGRULANDI" if r_hllm.crc_verified else "CRC DOGRULANAMADI"
        print(f"  [3] HARD + LLM BAZ MODEL (Soft-RF yok | {hllm_status}):")
        print(f"      {r_hllm.text}")
        print()

    step_no = 4 if r_hllm is not None else 3
    crc_label = "CRC-16 DOGRULANDI (MATEMATIKSEL ONAY)" if r_soft.crc_verified else "CRC DOGRULANAMADI"
    print(f"  [{step_no}] SOFTLORA-LLM KURTARILAN MESAJ ({crc_label}):")
    print(f"      Cikti : {r_soft.text}")
    if r_soft.uncertain_numbers:
        print(f"      Uyari : [BELIRSIZ] Sayisal/koordinat koruma kalkani aktif!")
        print(f"              Guvenilir olmayan rakamlar '?' ile maskelendi (halusinasyon = 0).")
        print(f"      Detay : {r_soft.display_text}")
    print(f"      Fark  : {highlight_diff(clean_msg, r_soft.text)}")
    print("-" * 78)
    sonuc_txt = (
        "TAM KURTARMA (100% ESIT)"
        if exact_ok
        else (
            f"KISMI KURTARMA + GUVENLI [BELIRSIZ] UYARISI ({len(r_soft.uncertain_positions)} maskeli karakter)"
            if r_soft.uncertain_numbers
            else f"KISMI KURTARMA ({soft_errs} kalan fark)"
        )
    )
    print(f"  SONUC           : {sonuc_txt}")
    print(f"  Entropi (ort)   : {float(demod['byte_entropy'].mean()):.3f} bit | "
          f"Supheli bayt: {r_soft.n_uncertain_bytes}/{len(raw)} | LLM degerlendirme: {r_soft.n_llm_evals}")
    print(f"{sep}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SoftLoRa-LLM: Elektronik harp karistirmasi altinda LoRa mesaj kurtarma demosu"
    )
    parser.add_argument(
        "--mesaj",
        type=str,
        default=None,
        help="Test edilecek taktik mesaj (belirtilmezse interaktif mod baslar).",
    )
    parser.add_argument(
        "--jsr",
        type=float,
        default=9.0,
        help="Karistirma-Sinyal Orani JSR (dB). Varsayilan: 9.0",
    )
    parser.add_argument(
        "--snr",
        type=float,
        default=6.0,
        help="Termal AWGN SNR (dB). Varsayilan: 6.0",
    )
    parser.add_argument(
        "--mod",
        type=str,
        default="mixed",
        choices=["mixed", "pulsed", "swept", "tone", "awgn"],
        help="EH karistirici modu. Varsayilan: mixed",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Tekrarlanabilirlik icin rastgele tohum. Varsayilan: 2026",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Yerel HuggingFace model kimligi. Varsayilan: {DEFAULT_MODEL_ID}",
    )
    parser.add_argument(
        "--no-hard-llm",
        action="store_true",
        help="Hard+LLM baz karsilastirmasini atlayarak daha hizli calistir.",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = parse_args()
    print(f"[SoftLoRa-LLM] Yerel dil modeli yukleniyor: {args.model} ...", flush=True)
    scorer = LLMScorer(model_id=args.model)
    print(f"[SoftLoRa-LLM] Hazir ({scorer.device}).", flush=True)

    if args.mesaj is not None:
        run_single_demo(
            mesaj=args.mesaj,
            snr_db=args.snr,
            jsr_db=args.jsr,
            mode=args.mod,
            seed=args.seed,
            scorer=scorer,
            show_hard_llm=not args.no_hard_llm,
        )
        return

    # Interactive mode
    ornek = "BOLGE KARTAL 39.9208K 32.8541D IKI IHA YAKLASIYOR DESTEK LAZIM"
    print("\nInteraktif Mod (Cikmak icin bos satir veya 'q' girin).")
    print(f"Ornek mesaj: {ornek}\n")
    seed = args.seed
    while True:
        try:
            user_msg = input("Taktik mesaj girin [Enter=ornek, q=cikis]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCikiliyor.")
            break
        if user_msg.lower() in ("q", "quit", "exit", "cikis"):
            break
        if not user_msg:
            user_msg = ornek
        run_single_demo(
            mesaj=user_msg,
            snr_db=args.snr,
            jsr_db=args.jsr,
            mode=args.mod,
            seed=seed,
            scorer=scorer,
            show_hard_llm=not args.no_hard_llm,
        )
        seed += 1


if __name__ == "__main__":
    main()
