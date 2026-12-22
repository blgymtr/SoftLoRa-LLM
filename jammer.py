"""Realistic digital Electronic Warfare (EW) jammers for baseband LoRa IQ.

100% offline, mathematical baseband DSP simulation (no RF transmission).
All jammer power levels follow standard EW Jammer-to-Signal Ratio (JSR):
    JSR_linear = E[|j[n]|^2] / E[|s[n]|^2] = 10^(jsr_db / 10)
averaged over the full packet duration. For pulsed/swept jammers with active
duty factor d < 1, instantaneous power during the active burst is P_J / d.
"""

from __future__ import annotations

import numpy as np

from lora_phy import FS, M


def _make_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _signal_power(iq: np.ndarray) -> float:
    pwr = float(np.mean(np.abs(iq) ** 2))
    return pwr if pwr > 0.0 else 1.0


def awgn_channel(
    iq: np.ndarray,
    snr_db: float,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Add circular complex AWGN at the specified baseband SNR (dB)."""
    gen = _make_rng(rng)
    iq_c = np.asarray(iq, dtype=np.complex128)
    sig_pwr = _signal_power(iq_c)
    noise_var = sig_pwr / (10.0 ** (snr_db / 10.0))
    noise = (
        gen.standard_normal(iq_c.shape) + 1j * gen.standard_normal(iq_c.shape)
    ) * np.sqrt(noise_var / 2.0)
    return (iq_c + noise).astype(np.complex64)


def _swept_chirp_waveform(
    n_samples: int,
    sig_pwr: float,
    jsr_db: float,
    sweep_rate: float,
    gen: np.random.Generator,
) -> np.ndarray:
    """Generate a realistic band-sweeping hostile chirp passing through the LoRa IF band.

    An EW sweep jammer sweeps continuously across a wider RF span (~3.2 * BW);
    whenever its instantaneous frequency crosses [-BW/2, +BW/2], it passes
    through the receiver IF filter and hits those subsets of symbols hard.
    """
    n_sym = max(1, n_samples // M)
    t = np.arange(n_samples, dtype=np.float64) / float(FS)

    # Sweep period across wider 3.2*BW band controlled by sweep_rate (sweeps per packet-ish)
    # Base LoRa chirp rate is BW^2 / M; sweep_rate scales how fast the jammer sweeps.
    sweep_bw = 3.2 * float(FS)
    # Ensure 1 to 3 passes through the LoRa band during a typical packet
    rate = max(float(sweep_rate), 0.05)
    sweep_period_s = max(float(n_samples) / (float(FS) * (1.8 * rate * 4.0 + 1.0)), 8.0 * M / float(FS))

    phase_offset = gen.uniform(0.0, sweep_period_s)
    tau = (t + phase_offset) % sweep_period_s  # sawtooth time in [0, T)
    # Instantaneous frequency sweeping from -sweep_bw/2 to +sweep_bw/2
    f_inst = -0.5 * sweep_bw + (sweep_bw / sweep_period_s) * tau
    # Optional random direction (up-sweep or down-sweep)
    if gen.random() < 0.5:
        f_inst = -f_inst

    # Receiver IF bandpass filter mask: passes |f_inst| <= 0.5 * FS
    in_band = np.abs(f_inst) <= (0.52 * float(FS))
    # Guarantee at least a meaningful sweep window hits the packet
    if np.mean(in_band) < 0.08:
        center = int(gen.integers(0, max(1, n_samples - 6 * M)))
        width = min(n_samples, max(4 * M, int(0.25 * n_samples)))
        in_band[:] = False
        in_band[center : min(n_samples, center + width)] = True
        # Linear sweep across [-0.5*FS, +0.5*FS] inside the active window
        idx = np.flatnonzero(in_band)
        f_inst[idx] = np.linspace(-0.48 * float(FS), 0.48 * float(FS), idx.size)

    # Integrate instantaneous frequency to phase + slight phase jitter
    phi = 2.0 * np.pi * np.cumsum(f_inst) / float(FS) + gen.uniform(0.0, 2.0 * np.pi)
    # Smooth soft envelope at IF band edges
    env = in_band.astype(np.float64)
    # Add realistic jammer PA/phase modulation broadband skirt inside active sweep
    chirp = np.exp(1j * phi)
    mod_noise = (
        gen.standard_normal(n_samples) + 1j * gen.standard_normal(n_samples)
    ) / np.sqrt(2.0)
    raw = env * (0.75 * chirp + np.sqrt(1.0 - 0.75**2) * mod_noise)

    raw_pwr = float(np.mean(np.abs(raw) ** 2))
    target_pwr = sig_pwr * (10.0 ** (jsr_db / 10.0))
    scale = np.sqrt(target_pwr / max(raw_pwr, 1e-12))
    return raw * scale


def swept_chirp_jammer(
    iq: np.ndarray,
    jsr_db: float,
    sweep_rate: float = 0.25,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Apply a band-sweeping hostile chirp jammer to baseband LoRa IQ."""
    gen = _make_rng(rng)
    iq_c = np.asarray(iq, dtype=np.complex128)
    j = _swept_chirp_waveform(iq_c.size, _signal_power(iq_c), jsr_db, sweep_rate, gen)
    return (iq_c + j).astype(np.complex64)


def _barrage_pulsed_waveform(
    n_samples: int,
    sig_pwr: float,
    jsr_db: float,
    duty: float,
    gen: np.random.Generator,
) -> np.ndarray:
    """Generate bursty high-power pulsed barrage EW jamming."""
    duty_c = float(np.clip(duty, 0.05, 1.0))
    target_active = max(M, int(round(n_samples * duty_c)))
    mask = np.zeros(n_samples, dtype=np.float64)

    if duty_c >= 0.99:
        mask[:] = 1.0
    else:
        # 2 to 4 realistic EW jammer bursts across the packet
        n_pulses = int(gen.integers(2, 5))
        # Partition total active samples across pulses
        weights = gen.uniform(0.5, 1.5, size=n_pulses)
        pulse_lens = np.maximum(M, np.round(target_active * weights / weights.sum()).astype(int))
        # Place pulses across packet segments so bursts hit localized spans
        seg_edges = np.linspace(0, n_samples, n_pulses + 1, dtype=int)
        for p_idx in range(n_pulses):
            seg_lo = seg_edges[p_idx]
            seg_hi = seg_edges[p_idx + 1]
            plen = min(int(pulse_lens[p_idx]), max(1, seg_hi - seg_lo))
            max_start = max(seg_lo, seg_hi - plen)
            start = int(gen.integers(seg_lo, max_start + 1)) if max_start > seg_lo else seg_lo
            mask[start : min(n_samples, start + plen)] = 1.0

    # Complex circular Gaussian barrage noise inside active pulses
    barrage = (
        gen.standard_normal(n_samples) + 1j * gen.standard_normal(n_samples)
    ) / np.sqrt(2.0)
    raw = mask * barrage
    raw_pwr = float(np.mean(np.abs(raw) ** 2))
    target_pwr = sig_pwr * (10.0 ** (jsr_db / 10.0))
    scale = np.sqrt(target_pwr / max(raw_pwr, 1e-12))
    return raw * scale


def barrage_pulsed_jammer(
    iq: np.ndarray,
    jsr_db: float,
    duty: float = 0.35,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Apply a bursty pulsed barrage EW jammer to baseband LoRa IQ."""
    gen = _make_rng(rng)
    iq_c = np.asarray(iq, dtype=np.complex128)
    j = _barrage_pulsed_waveform(iq_c.size, _signal_power(iq_c), jsr_db, duty, gen)
    return (iq_c + j).astype(np.complex64)


def _tone_waveform(
    n_samples: int,
    sig_pwr: float,
    jsr_db: float,
    n_tones: int,
    gen: np.random.Generator,
) -> np.ndarray:
    """Generate multi-tone narrowband continuous-wave (CW) jammer."""
    k_tones = max(1, int(n_tones))
    t = np.arange(n_samples, dtype=np.float64) / float(FS)
    freqs = gen.uniform(-0.45 * float(FS), 0.45 * float(FS), size=k_tones)
    phases = gen.uniform(0.0, 2.0 * np.pi, size=k_tones)
    raw = np.zeros(n_samples, dtype=np.complex128)
    for f, ph in zip(freqs, phases):
        raw += np.exp(1j * (2.0 * np.pi * f * t + ph))
    raw_pwr = float(np.mean(np.abs(raw) ** 2))
    target_pwr = sig_pwr * (10.0 ** (jsr_db / 10.0))
    scale = np.sqrt(target_pwr / max(raw_pwr, 1e-12))
    return raw * scale


def tone_jammer(
    iq: np.ndarray,
    jsr_db: float,
    n_tones: int = 3,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Apply multi-tone narrowband EW jamming to baseband LoRa IQ."""
    gen = _make_rng(rng)
    iq_c = np.asarray(iq, dtype=np.complex128)
    j = _tone_waveform(iq_c.size, _signal_power(iq_c), jsr_db, n_tones, gen)
    return (iq_c + j).astype(np.complex64)


def apply_ew_channel(
    iq: np.ndarray,
    snr_db: float = 6.0,
    jsr_db: float = 9.0,
    mode: str = "mixed",
    rng: np.random.Generator | int | None = None,
    duty: float = 0.35,
    sweep_rate: float = 0.25,
    n_tones: int = 3,
) -> np.ndarray:
    """Pass baseband LoRa IQ through AWGN + realistic digital EW jammer.

    Args:
        iq: Clean complex baseband LoRa IQ from lora_phy.modulate().
        snr_db: Thermal AWGN signal-to-noise ratio in dB.
        jsr_db: Total average jammer-to-signal ratio in dB.
        mode: One of "awgn", "pulsed", "swept", "tone", "mixed".
            In "mixed" mode, total JSR power is split 55% pulsed barrage,
            35% swept chirp, and 10% multi-tone CW.
        rng: NumPy Generator, integer seed, or None.
        duty: Active duty cycle for pulsed barrage component.
        sweep_rate: Sweep speed parameter for swept chirp component.
        n_tones: Number of CW tones for tone component.

    Returns:
        Corrupted complex64 baseband IQ array.
    """
    gen = _make_rng(rng)
    iq_c = np.asarray(iq, dtype=np.complex128)
    sig_pwr = _signal_power(iq_c)

    # First apply thermal AWGN
    rx = awgn_channel(iq_c, snr_db=snr_db, rng=gen).astype(np.complex128)

    mode_l = mode.lower().strip()
    if mode_l == "awgn" or jsr_db <= -90.0:
        return rx.astype(np.complex64)

    if mode_l == "pulsed":
        j = _barrage_pulsed_waveform(iq_c.size, sig_pwr, jsr_db, duty, gen)
    elif mode_l == "swept":
        j = _swept_chirp_waveform(iq_c.size, sig_pwr, jsr_db, sweep_rate, gen)
    elif mode_l == "tone":
        j = _tone_waveform(iq_c.size, sig_pwr, jsr_db, n_tones, gen)
    elif mode_l == "mixed":
        # Split total jammer linear power cleanly so exact total JSR == jsr_db
        # 55% pulsed barrage (-2.60 dB), 35% swept chirp (-4.56 dB), 10% multi-tone (-10.0 dB)
        j_pulsed = _barrage_pulsed_waveform(
            iq_c.size, sig_pwr, jsr_db + 10.0 * np.log10(0.55), duty, gen
        )
        j_swept = _swept_chirp_waveform(
            iq_c.size, sig_pwr, jsr_db + 10.0 * np.log10(0.35), sweep_rate, gen
        )
        j_tone = _tone_waveform(
            iq_c.size, sig_pwr, jsr_db + 10.0 * np.log10(0.10), n_tones, gen
        )
        j = j_pulsed + j_swept + j_tone
    else:
        raise ValueError(f"Unknown EW jammer mode: {mode!r}")

    return (rx + j).astype(np.complex64)
