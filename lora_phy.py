"""Mathematically faithful baseband LoRa Chirp Spread Spectrum (CSS) PHY.

Parameters:
    SF = 7 (128 chips/symbol, 7 bits/symbol)
    BW = 125_000 Hz
    FS = 125_000 Hz (1x complex baseband IQ, 128 samples/symbol)
    CR = 4/7 (systematic Hamming(7,4) per 4-bit nibble)
    Gray coding + LoRa diagonal bit-interleaving
    CRC-16-CCITT (poly 0x1021, init 0xFFFF) appended big-endian (2 bytes)

Because CR = 4/7 and SF = 7, every nibble encodes to 7 bits and every byte
(2 nibbles = 14 coded bits) maps to exactly 2 LoRa symbols (256 IQ samples).
Total IQ length for an L-byte payload is 256 * (L + 2) complex64 samples.
"""

from __future__ import annotations

import numpy as np
from scipy.special import i0e, logsumexp

SF: int = 7
M: int = 1 << SF  # 128 chips per symbol
BW: int = 125_000
FS: int = 125_000
CR_NUM: int = 4
CR_DEN: int = 7

# Base upchirp and conjugate downchirp (unit-amplitude chips, unitary FFT energy = M)
_N = np.arange(M, dtype=np.float64)
BASE_UPCHIRP: np.ndarray = np.exp(1j * np.pi * (_N ** 2) / M).astype(np.complex128)
BASE_DOWNCHIRP: np.ndarray = np.conj(BASE_UPCHIRP)

# Systematic Hamming(7,4) generator matrix G (4x7) and parity-check matrix H (3x7)
# Data bits: [d0, d1, d2, d3] (MSB..LSB of 4-bit nibble)
# Parity bits:
#   p0 = d0 ^ d1 ^ d2
#   p1 = d1 ^ d2 ^ d3
#   p2 = d0 ^ d1 ^ d3
_G = np.array(
    [
        [1, 0, 0, 0, 1, 0, 1],
        [0, 1, 0, 0, 1, 1, 1],
        [0, 0, 1, 0, 1, 1, 0],
        [0, 0, 0, 1, 0, 1, 1],
    ],
    dtype=np.uint8,
)

_H = np.array(
    [
        [1, 1, 1, 0, 1, 0, 0],
        [0, 1, 1, 1, 0, 1, 0],
        [1, 1, 0, 1, 0, 0, 1],
    ],
    dtype=np.uint8,
)

# Precompute all 16 Hamming(7,4) codewords: shape (16, 7), values in {0, 1}
_NIBBLES = np.arange(16, dtype=np.uint8)
_NIBBLE_BITS = ((_NIBBLES[:, None] >> np.array([3, 2, 1, 0], dtype=np.uint8)) & 1).astype(np.uint8)
HAMMING_CODEBOOK: np.ndarray = ((_NIBBLE_BITS @ _G) & 1).astype(np.uint8)  # (16, 7)

# Precompute hard syndrome lookup table (syndrome 0..7 -> bit index to flip, or -1)
_SYNDROME_TO_BIT = np.full(8, -1, dtype=np.int8)
for _col in range(7):
    _syn = int((_H[0, _col] << 2) | (_H[1, _col] << 1) | _H[2, _col])
    _SYNDROME_TO_BIT[_syn] = _col

# Precompute Gray coding tables for SF=7 (0..127)
# RX bin k -> Gray code bits: g = k ^ (k >> 1) (adjacent FFT bins differ by 1 bit)
# TX bits g -> FFT bin k: inverse Gray
_BINS = np.arange(M, dtype=np.int32)
BIN_TO_GRAY: np.ndarray = _BINS ^ (_BINS >> 1)
GRAY_TO_BIN: np.ndarray = np.empty(M, dtype=np.int32)
GRAY_TO_BIN[BIN_TO_GRAY] = _BINS

# For each bit position b in 0..6 (MSB=0 .. LSB=6), which FFT bins have bit b == 1 vs 0
_BIT_SHIFTS = np.arange(SF - 1, -1, -1, dtype=np.int32)  # [6, 5, 4, 3, 2, 1, 0]
_GRAY_BIT_MATRIX: np.ndarray = ((BIN_TO_GRAY[:, None] >> _BIT_SHIFTS[None, :]) & 1).astype(np.uint8)  # (128, 7)
_BINS_BIT_1: list[np.ndarray] = [np.flatnonzero(_GRAY_BIT_MATRIX[:, b] == 1) for b in range(SF)]
_BINS_BIT_0: list[np.ndarray] = [np.flatnonzero(_GRAY_BIT_MATRIX[:, b] == 0) for b in range(SF)]


def crc16(data: bytes) -> int:
    """Compute CRC-16-CCITT (poly=0x1021, init=0xFFFF, no final XOR)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def crc_bytes(payload: bytes) -> bytes:
    """Return 2-byte big-endian CRC-16-CCITT for payload."""
    return crc16(payload).to_bytes(2, byteorder="big")


def check_crc(payload: bytes, rx_crc_bytes: bytes) -> bool:
    """Verify whether payload matches the 2-byte big-endian CRC."""
    if len(rx_crc_bytes) != 2:
        return False
    return crc_bytes(payload) == bytes(rx_crc_bytes)


def _interleave(codewords: np.ndarray) -> np.ndarray:
    """LoRa diagonal bit-interleaver across blocks of SF=7 codewords.

    Input:  codewords shape (n_nibbles, 7)
    Output: sym_bits  shape (n_nibbles, 7)
    """
    n_nibbles = codewords.shape[0]
    sym_bits = np.empty_like(codewords)
    for start in range(0, n_nibbles, SF):
        end = min(start + SF, n_nibbles)
        r = end - start
        blk = codewords[start:end]  # (r, 7)
        out = sym_bits[start:end]
        for j in range(CR_DEN):
            for i in range(r):
                out[(i + j) % r, j] = blk[i, j]
    return sym_bits


def _deinterleave(sym_array: np.ndarray) -> np.ndarray:
    """Inverse of _interleave for arbitrary trailing dimensions.

    Input:  sym_array shape (n_nibbles, 7, ...)
    Output: cw_array  shape (n_nibbles, 7, ...)
    """
    n_nibbles = sym_array.shape[0]
    cw_array = np.empty_like(sym_array)
    for start in range(0, n_nibbles, SF):
        end = min(start + SF, n_nibbles)
        r = end - start
        blk = sym_array[start:end]
        out = cw_array[start:end]
        for j in range(CR_DEN):
            for i in range(r):
                out[i, j] = blk[(i + j) % r, j]
    return cw_array


def _bytes_to_nibbles(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    nibbles = np.empty(arr.size * 2, dtype=np.uint8)
    nibbles[0::2] = (arr >> 4) & 0x0F
    nibbles[1::2] = arr & 0x0F
    return nibbles


def _nibbles_to_bytes(nibbles: np.ndarray) -> bytes:
    hi = (nibbles[0::2].astype(np.uint8) & 0x0F) << 4
    lo = nibbles[1::2].astype(np.uint8) & 0x0F
    return (hi | lo).tobytes()


def modulate(payload: bytes) -> np.ndarray:
    """Modulate payload bytes + 2-byte CRC-16 into complex64 LoRa baseband IQ.

    Args:
        payload: Raw payload bytes (length L >= 1).

    Returns:
        Complex64 baseband IQ array of shape (256 * (L + 2),).
    """
    if not isinstance(payload, (bytes, bytearray)):
        raise TypeError("payload must be bytes or bytearray")
    frame = bytes(payload) + crc_bytes(bytes(payload))
    nibbles = _bytes_to_nibbles(frame)  # shape (2*(L+2),)
    codewords = HAMMING_CODEBOOK[nibbles]  # shape (n_sym, 7)
    sym_bits = _interleave(codewords)  # shape (n_sym, 7)

    # Pack 7 bits per symbol into integer 0..127 and apply inverse Gray mapping
    weights = (1 << _BIT_SHIFTS).astype(np.int32)
    gray_vals = (sym_bits.astype(np.int32) * weights[None, :]).sum(axis=1)
    sym_bins = GRAY_TO_BIN[gray_vals]  # FFT bin index k in 0..127

    # Synthesize LoRa CSS chirps: x_k[n] = exp(j*pi*n^2/M + j*2*pi*k*n/M)
    phase_shift = np.exp(1j * 2.0 * np.pi * np.outer(sym_bins, _N) / M)
    iq_mat = phase_shift * BASE_UPCHIRP[None, :]
    return iq_mat.reshape(-1).astype(np.complex64)


def _hard_hamming74_decode(cw_bits: np.ndarray) -> np.ndarray:
    """Classical hard-decision Hamming(7,4) syndrome decoder.

    Args:
        cw_bits: shape (n_nibbles, 7) uint8 in {0, 1}.

    Returns:
        Decoded 4-bit nibbles shape (n_nibbles,) uint8 in 0..15.
    """
    corrected = cw_bits.copy()
    # Compute 3-bit syndrome for each codeword
    syn_bits = (corrected @ _H.T) & 1  # (n_nibbles, 3)
    syn_idx = (syn_bits[:, 0] << 2) | (syn_bits[:, 1] << 1) | syn_bits[:, 2]
    flip_pos = _SYNDROME_TO_BIT[syn_idx]
    need_flip = flip_pos >= 0
    if np.any(need_flip):
        rows = np.flatnonzero(need_flip)
        corrected[rows, flip_pos[rows]] ^= 1
    data_bits = corrected[:, :4]
    nibbles = (
        (data_bits[:, 0] << 3)
        | (data_bits[:, 1] << 2)
        | (data_bits[:, 2] << 1)
        | data_bits[:, 3]
    ).astype(np.uint8)
    return nibbles


def demodulate_soft(iq: np.ndarray, noise_var: float | None = None) -> dict:
    """Soft + hard baseband LoRa CSS demodulator with exact MAP byte posteriors.

    Performs conjugate downchirp de-chirping + 128-pt unitary FFT, robust per-symbol
    noise/jammer variance estimation, exact non-coherent Ricean symbol log-posteriors,
    de-Gray bit LLRs, de-interleaving, exact MAP Hamming(7,4) nibble log-posteriors,
    and combined (L, 256) normalized byte log-probabilities.

    Args:
        iq: Complex baseband IQ array of length 256 * (L + 2).
        noise_var: Optional known per-sample complex noise variance. If None,
            estimated robustly per symbol from non-peak FFT bins.

    Returns:
        Dictionary with keys:
            - "hard_bytes": bytes (L payload bytes, classical hard LoRa)
            - "hard_crc_ok": bool
            - "byte_log_probs": np.ndarray shape (L, 256) float32
            - "byte_entropy": np.ndarray shape (L,) float32 (bits, 0..8)
            - "crc_hard_bytes": bytes (2 bytes)
            - "crc_log_probs": np.ndarray shape (2, 256) float32
            - "symbol_snr_db": np.ndarray shape (n_sym,) float32
    """
    iq_c = np.asarray(iq, dtype=np.complex128).ravel()
    if iq_c.size == 0 or (iq_c.size % (2 * M)) != 0:
        raise ValueError(
            f"IQ length must be a positive multiple of {2 * M} (2 symbols/byte); got {iq_c.size}"
        )

    n_sym = iq_c.size // M
    n_total_bytes = n_sym // 2
    if n_total_bytes < 3:
        raise ValueError(f"Frame too short ({n_total_bytes} total bytes; need >= 1 payload + 2 CRC)")
    payload_len = n_total_bytes - 2

    # 1. De-chirp & unitary 128-pt FFT
    iq_mat = iq_c.reshape(n_sym, M)
    dechirped = iq_mat * BASE_DOWNCHIRP[None, :]
    fft_out = np.fft.fft(dechirped, axis=1) / np.sqrt(float(M))
    mag = np.abs(fft_out)  # (n_sym, 128)
    pwr = mag * mag

    # 2. Classical hard-decision LoRa path
    hard_bins = np.argmax(pwr, axis=1)
    hard_gray = BIN_TO_GRAY[hard_bins]
    hard_sym_bits = ((hard_gray[:, None] >> _BIT_SHIFTS[None, :]) & 1).astype(np.uint8)
    hard_cw_bits = _deinterleave(hard_sym_bits)
    hard_nibbles = _hard_hamming74_decode(hard_cw_bits)
    hard_all_bytes = _nibbles_to_bytes(hard_nibbles)
    hard_bytes = hard_all_bytes[:payload_len]
    crc_hard_bytes = hard_all_bytes[payload_len : payload_len + 2]
    hard_crc_ok = check_crc(hard_bytes, crc_hard_bytes)

    # 3. Robust per-symbol noise/jammer variance estimation
    pwr_sorted = np.sort(pwr, axis=1)
    non_peak_pwr = pwr_sorted[:, :-1]  # 127 non-peak bins
    peak_pwr = pwr_sorted[:, -1]

    if noise_var is None:
        # Exponential(mean=sigma^2) has median = sigma^2 * ln(2).
        # Taking max(median/ln(2), mean) stays exact under AWGN while immediately
        # inflating local variance when swept-chirp / partial-band jammers dump
        # concentrated energy into a subset of FFT bins.
        var_med = np.median(non_peak_pwr, axis=1) / np.log(2.0)
        var_mean = np.mean(non_peak_pwr, axis=1)
        var_s = np.maximum(var_med, var_mean)
        var_s = np.maximum(var_s, 1e-6)
    else:
        var_s = np.full(n_sym, max(float(noise_var), 1e-6), dtype=np.float64)

    # Estimated pre-dechirp baseband SNR per symbol in dB (equals snr_db in AWGN)
    est_sig_pwr = np.maximum(peak_pwr - var_s, 1e-6) / float(M)
    symbol_snr_db = (10.0 * np.log10(est_sig_pwr / var_s)).astype(np.float32)

    # 4. Exact non-coherent symbol log-posteriors: log I_0(2*A*|Y[m]| / sigma^2)
    # Unit-amplitude LoRa chips have matched-filter peak amplitude A = sqrt(M).
    # Numerically stable via exponentially scaled Bessel i0e(x) = I_0(x) * exp(-x).
    amp = np.sqrt(float(M))
    x = (2.0 * amp * mag) / var_s[:, None]
    sym_log_lik = np.log(np.maximum(i0e(x), 1e-300)) + x
    sym_log_post = sym_log_lik - logsumexp(sym_log_lik, axis=1, keepdims=True)  # (n_sym, 128)

    # 5. De-Gray -> exact per-bit marginal log-probabilities (and LLRs)
    bit_log_p0 = np.empty((n_sym, SF), dtype=np.float64)
    bit_log_p1 = np.empty((n_sym, SF), dtype=np.float64)
    for b in range(SF):
        lp0 = logsumexp(sym_log_post[:, _BINS_BIT_0[b]], axis=1)
        lp1 = logsumexp(sym_log_post[:, _BINS_BIT_1[b]], axis=1)
        norm = np.logaddexp(lp0, lp1)
        bit_log_p0[:, b] = lp0 - norm
        bit_log_p1[:, b] = lp1 - norm

    # 6. De-interleave bit log-probabilities back to Hamming(7,4) codewords
    cw_log_p0 = _deinterleave(bit_log_p0)  # (n_sym, 7)
    cw_log_p1 = _deinterleave(bit_log_p1)  # (n_sym, 7)

    # 7. Exact MAP log-likelihood over all 16 Hamming(7,4) nibble codewords
    cb = HAMMING_CODEBOOK.astype(np.float64)  # (16, 7)
    # nib_log_lik[n, v] = sum_j (cb[v,j]*cw_log_p1[n,j] + (1-cb[v,j])*cw_log_p0[n,j])
    nib_log_lik = cw_log_p1 @ cb.T + cw_log_p0 @ (1.0 - cb.T)  # (n_sym, 16)
    nib_log_post = nib_log_lik - logsumexp(nib_log_lik, axis=1, keepdims=True)  # (n_sym, 16)

    # 8. Combine high & low nibbles into exact (n_total_bytes, 256) byte log-probabilities
    hi_lp = nib_log_post[0::2]  # (n_total_bytes, 16)
    lo_lp = nib_log_post[1::2]  # (n_total_bytes, 16)
    all_byte_lp = (hi_lp[:, :, None] + lo_lp[:, None, :]).reshape(n_total_bytes, 256)
    all_byte_lp = all_byte_lp - logsumexp(all_byte_lp, axis=1, keepdims=True)

    byte_log_probs_64 = all_byte_lp[:payload_len]
    crc_log_probs_64 = all_byte_lp[payload_len : payload_len + 2]

    # Shannon entropy in bits (0..8)
    probs = np.exp(byte_log_probs_64)
    # Safe 0 * log(0) = 0
    entropy = -np.sum(probs * (byte_log_probs_64 / np.log(2.0)), axis=1)
    entropy = np.clip(entropy, 0.0, 8.0).astype(np.float32)

    # Cast to float32 and re-normalize in float32 for clean exp(lp).sum() == 1
    byte_log_probs = byte_log_probs_64.astype(np.float32)
    byte_log_probs -= logsumexp(byte_log_probs, axis=1, keepdims=True).astype(np.float32)
    crc_log_probs = crc_log_probs_64.astype(np.float32)
    crc_log_probs -= logsumexp(crc_log_probs, axis=1, keepdims=True).astype(np.float32)

    return {
        "hard_bytes": hard_bytes,
        "hard_crc_ok": bool(hard_crc_ok),
        "byte_log_probs": byte_log_probs,
        "byte_entropy": entropy,
        "crc_hard_bytes": crc_hard_bytes,
        "crc_log_probs": crc_log_probs,
        "symbol_snr_db": symbol_snr_db,
    }
