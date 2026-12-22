"""Verification & EW jamming calibration suite for SoftLoRa-LLM PHY."""

from __future__ import annotations

import numpy as np

from jammer import apply_ew_channel, awgn_channel, barrage_pulsed_jammer, swept_chirp_jammer, tone_jammer
from lora_phy import (
    BW,
    CR_DEN,
    CR_NUM,
    FS,
    M,
    SF,
    check_crc,
    crc16,
    crc_bytes,
    demodulate_soft,
    modulate,
)
from veri import MESAJLAR, numeric_mask, validate_dataset


def test_dataset_and_mask() -> None:
    validate_dataset()
    sample = "BOLGE KARTAL 39.9208K 32.8541D SAAT 14:35 2 IHA"
    mask = numeric_mask(sample)
    assert len(mask) == len(sample)
    marked = "".join(ch for ch, m in zip(sample, mask) if m)
    assert marked == "39.920832.854114:352", f"Unexpected numeric mask extract: {marked!r}"
    # Standalone punctuation not between digits must NOT be marked
    mask2 = numeric_mask("TEST. A, B: 1.5, 2,3 09:05.")
    marked2 = "".join(ch for ch, m in zip("TEST. A, B: 1.5, 2,3 09:05.", mask2) if m)
    assert marked2 == "1.52,309:05", f"Unexpected numeric mask2 extract: {marked2!r}"
    print("[PASS] Dataset validation (50 unique ASCII messages, 55-120B) & numeric_mask")


def test_clean_roundtrip() -> None:
    rng = np.random.default_rng(12345)
    crc_pass = 0
    total_byte_err = 0
    total_bytes = 0
    snr_estimates = []

    for msg in MESAJLAR:
        raw = msg.encode("ascii")
        iq = modulate(raw)
        assert iq.dtype == np.complex64
        assert iq.shape == (2 * M * (len(raw) + 2),)

        # Zero-noise exact check
        res0 = demodulate_soft(iq)
        assert res0["hard_bytes"] == raw
        assert res0["hard_crc_ok"] is True
        assert res0["crc_hard_bytes"] == crc_bytes(raw)
        assert check_crc(raw, res0["crc_hard_bytes"]) is True
        assert crc16(raw) == int.from_bytes(res0["crc_hard_bytes"], "big")

        # Clean AWGN SNR = 20 dB
        iq_rx = awgn_channel(iq, snr_db=20.0, rng=rng)
        res = demodulate_soft(iq_rx)

        assert res["byte_log_probs"].shape == (len(raw), 256)
        assert res["byte_log_probs"].dtype == np.float32
        assert res["byte_entropy"].shape == (len(raw),)
        assert res["byte_entropy"].dtype == np.float32
        assert res["crc_log_probs"].shape == (2, 256)
        assert res["crc_log_probs"].dtype == np.float32
        assert res["symbol_snr_db"].shape == (2 * (len(raw) + 2),)
        assert res["symbol_snr_db"].dtype == np.float32

        # Probability normalization check
        row_sums = np.exp(res["byte_log_probs"]).sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-4), f"Byte prob sum drift: {row_sums.min()}..{row_sums.max()}"
        crc_sums = np.exp(res["crc_log_probs"]).sum(axis=1)
        assert np.allclose(crc_sums, 1.0, atol=1e-4)
        assert np.all((res["byte_entropy"] >= 0.0) & (res["byte_entropy"] <= 8.0))
        assert float(res["byte_entropy"].mean()) < 0.01

        if res["hard_crc_ok"] and res["hard_bytes"] == raw:
            crc_pass += 1
        total_byte_err += sum(a != b for a, b in zip(raw, res["hard_bytes"]))
        total_bytes += len(raw)
        snr_estimates.append(float(res["symbol_snr_db"].mean()))

    assert crc_pass == len(MESAJLAR), f"Clean CRC pass {crc_pass}/{len(MESAJLAR)}"
    assert total_byte_err == 0, f"Clean byte errors: {total_byte_err}"
    print(
        f"[PASS] Clean round-trip (SNR=20 dB): {crc_pass}/{len(MESAJLAR)} CRC OK (100.0%), "
        f"0/{total_bytes} byte errors, mean est SNR={np.mean(snr_estimates):.1f} dB"
    )


def test_individual_jammers() -> None:
    raw = MESAJLAR[0].encode("ascii")
    iq = modulate(raw)
    for name, fn in [
        ("swept_chirp", lambda x, r: swept_chirp_jammer(x, jsr_db=9.0, rng=r)),
        ("barrage_pulsed", lambda x, r: barrage_pulsed_jammer(x, jsr_db=9.0, duty=0.35, rng=r)),
        ("tone", lambda x, r: tone_jammer(x, jsr_db=9.0, n_tones=3, rng=r)),
    ]:
        rx = fn(iq, np.random.default_rng(7))
        assert rx.shape == iq.shape and rx.dtype == np.complex64
        j = rx.astype(np.complex128) - iq.astype(np.complex128)
        meas_jsr = 10.0 * np.log10(np.mean(np.abs(j) ** 2) / np.mean(np.abs(iq) ** 2))
        assert abs(meas_jsr - 9.0) < 0.25, f"{name} measured JSR {meas_jsr:.2f} dB != 9.0 dB"
        res = demodulate_soft(rx)
        assert np.allclose(np.exp(res["byte_log_probs"]).sum(axis=1), 1.0, atol=1e-4)
    print("[PASS] Individual jammers (swept_chirp, barrage_pulsed, tone) exact JSR calibration")


def run_jsr_sweep(mode: str = "mixed", snr_db: float = 6.0, jsr_list: list[float] | None = None) -> list[dict]:
    if jsr_list is None:
        jsr_list = [0.0, 3.0, 6.0, 7.5, 8.0, 8.5, 9.0, 10.5, 12.0]

    print(f"\n=== JSR SWEEP | mode={mode} | snr_db={snr_db:.1f} dB | N={len(MESAJLAR)} msgs ===")
    header = (
        f"{'JSR(dB)':>7} | {'HardCRC%':>8} | {'SoftMAP%':>8} | {'HardErr/Pkt':>11} | "
        f"{'CorrTop1%':>9} | {'CorrTop3%':>9} | {'CorrTop5%':>9} | {'AsciiTop5%':>10} | "
        f"{'Ent(Err/Ok)':>11}"
    )
    print(header)
    print("-" * len(header))

    ascii_bytes = np.arange(32, 127, dtype=np.int32)
    rows = []
    for jsr_db in jsr_list:
        rng = np.random.default_rng(2026)
        hard_ok = 0
        soft_map_ok = 0
        total_hard_errs = 0
        corr_top1 = 0
        corr_top3 = 0
        corr_top5 = 0
        corr_ascii_top5 = 0
        corr_entropies = []
        ok_entropies = []

        for msg in MESAJLAR:
            raw = msg.encode("ascii")
            iq = modulate(raw)
            rx = apply_ew_channel(iq, snr_db=snr_db, jsr_db=jsr_db, mode=mode, rng=rng)
            res = demodulate_soft(rx)

            if res["hard_crc_ok"] and res["hard_bytes"] == raw:
                hard_ok += 1

            soft_bytes = bytes(np.argmax(res["byte_log_probs"], axis=1).tolist())
            soft_crc = bytes(np.argmax(res["crc_log_probs"], axis=1).tolist())
            if soft_bytes == raw and check_crc(soft_bytes, soft_crc):
                soft_map_ok += 1

            lp = res["byte_log_probs"]
            ent = res["byte_entropy"]
            for i, true_b in enumerate(raw):
                if res["hard_bytes"][i] != true_b:
                    total_hard_errs += 1
                    corr_entropies.append(float(ent[i]))
                    order = np.argsort(-lp[i])
                    rank = int(np.flatnonzero(order == true_b)[0]) + 1
                    if rank <= 1:
                        corr_top1 += 1
                    if rank <= 3:
                        corr_top3 += 1
                    if rank <= 5:
                        corr_top5 += 1
                    ascii_order = ascii_bytes[np.argsort(-lp[i, ascii_bytes])]
                    a_rank = int(np.flatnonzero(ascii_order == true_b)[0]) + 1
                    if a_rank <= 5:
                        corr_ascii_top5 += 1
                else:
                    ok_entropies.append(float(ent[i]))

        n = len(MESAJLAR)
        hard_pct = 100.0 * hard_ok / n
        soft_pct = 100.0 * soft_map_ok / n
        err_per_pkt = total_hard_errs / n
        t1 = 100.0 * corr_top1 / max(total_hard_errs, 1)
        t3 = 100.0 * corr_top3 / max(total_hard_errs, 1)
        t5 = 100.0 * corr_top5 / max(total_hard_errs, 1)
        at5 = 100.0 * corr_ascii_top5 / max(total_hard_errs, 1)
        e_err = float(np.mean(corr_entropies)) if corr_entropies else 0.0
        e_ok = float(np.mean(ok_entropies)) if ok_entropies else 0.0

        print(
            f"{jsr_db:7.1f} | {hard_pct:7.1f}% | {soft_pct:7.1f}% | {err_per_pkt:11.2f} | "
            f"{t1:8.1f}% | {t3:8.1f}% | {t5:8.1f}% | {at5:9.1f}% | {e_err:4.2f} / {e_ok:4.2f}"
        )
        rows.append(
            {
                "mode": mode,
                "snr_db": snr_db,
                "jsr_db": jsr_db,
                "hard_crc_pct": hard_pct,
                "soft_map_pct": soft_pct,
                "hard_err_per_pkt": err_per_pkt,
                "corr_top1_pct": t1,
                "corr_top3_pct": t3,
                "corr_top5_pct": t5,
                "corr_ascii_top5_pct": at5,
                "ent_err": e_err,
                "ent_ok": e_ok,
            }
        )
    return rows


def main() -> None:
    print(f"LoRa PHY config: SF={SF}, M={M}, BW={BW} Hz, FS={FS} Hz, CR={CR_NUM}/{CR_DEN} (Hamming(7,4))")
    test_dataset_and_mask()
    test_clean_roundtrip()
    test_individual_jammers()

    for mode in ("mixed", "pulsed", "swept"):
        run_jsr_sweep(mode=mode, snr_db=6.0)


if __name__ == "__main__":
    main()
