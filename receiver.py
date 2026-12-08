"""Student 2: microphone recorder and FFT-based BFSK decoder.

Compatible with Student 1's transmitter: 0=1000 Hz, 1=2000 Hz,
48 kHz sample rate, 0.1 seconds/bit by default.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

FREQ_0 = 1000
FREQ_1 = 2000
SAMPLE_RATE = 48000
DEFAULT_BITS = "10110010101100101100101011001010"


def read_wav(path):
    """Return (sampling rate, mono samples scaled to approximately [-1, 1])."""
    sample_rate, audio = wavfile.read(path)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        scale = max(abs(int(info.min)), abs(int(info.max)))
        audio = audio.astype(np.float64) / scale
    else:
        audio = audio.astype(np.float64)
    return sample_rate, audio


def record_audio(seconds, output_path, sample_rate=SAMPLE_RATE):
    """Record actual microphone audio; never synthesize received WAV files."""
    if seconds <= 0:
        raise ValueError("Recording duration must be positive")
    import sounddevice as sd
    print(f"Recording for {seconds:g} seconds. Play the signal on the other laptop now.")
    audio = sd.rec(int(round(seconds * sample_rate)), samplerate=sample_rate,
                   channels=1, dtype="float32")
    sd.wait()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(target, sample_rate, audio[:, 0])
    print(f"Saved microphone recording: {target}")


def detect_start(audio, sample_rate):
    """Rough onset detection; inspect recording and use --start if it fails.

    Uses short RMS frames. Expects some initial quiet before the transmitted signal.
    """
    frame_size = max(1, round(0.010 * sample_rate))
    hop = max(1, round(0.005 * sample_rate))
    if len(audio) < frame_size:
        raise ValueError("Recording is too short")
    starts = np.arange(0, len(audio) - frame_size + 1, hop)
    rms = np.array([np.sqrt(np.mean(audio[i:i + frame_size] ** 2))
                    for i in starts])
    quiet_reference = np.median(rms[:max(1, min(len(rms), int(0.2 * sample_rate / hop)))])
    threshold = max(float(rms.max()) * 0.10, float(quiet_reference) * 4, 1e-5)
    indices = np.flatnonzero(rms > threshold)
    if len(indices) == 0:
        raise ValueError("Could not detect the signal start; specify --start manually")
    return starts[indices[0]] / sample_rate


def decode_bits(audio, sample_rate, duration=0.1, count=32, start=0.0):
    """Decode each interval by comparing FFT magnitudes at 1000 and 2000 Hz.

    Analyze the center 80% of each interval to avoid bit-transition artifacts.
    """
    if duration <= 0 or count <= 0 or start < 0:
        raise ValueError("Duration and bit count must be positive; start cannot be negative")
    samples_per_bit = round(sample_rate * duration)
    if samples_per_bit < 10:
        raise ValueError("Too few samples per bit")
    start_sample = round(start * sample_rate)
    if start_sample + count * samples_per_bit > len(audio):
        raise ValueError("Not enough recorded audio for requested bits and start time")

    bits = []
    margins = []
    for i in range(count):
        left = start_sample + i * samples_per_bit
        segment = audio[left + samples_per_bit // 10:
                        left + samples_per_bit - samples_per_bit // 10]
        # Hann window reduces spectral leakage from window boundaries.
        spectrum = np.abs(np.fft.rfft(segment * np.hanning(len(segment))))
        frequencies = np.fft.rfftfreq(len(segment), d=1.0 / sample_rate)
        power0 = spectrum[np.argmin(np.abs(frequencies - FREQ_0))]
        power1 = spectrum[np.argmin(np.abs(frequencies - FREQ_1))]
        bits.append("0" if power0 >= power1 else "1")
        margins.append(float(abs(power1 - power0) / max(power1 + power0, 1e-12)))
    return "".join(bits), margins


def bit_error_rate(sent, received):
    if len(sent) != len(received):
        raise ValueError("Expected and decoded bit strings must have equal length")
    if not sent or any(x not in "01" for x in sent + received):
        raise ValueError("Both strings must contain binary digits")
    errors = sum(a != b for a, b in zip(sent, received))
    return errors, errors / len(sent)


def main():
    parser = argparse.ArgumentParser(description="Acoustic Messenger BFSK receiver")
    sub = parser.add_subparsers(dest="action", required=True)
    p_rec = sub.add_parser("record", help="Record real sound through the microphone")
    p_rec.add_argument("--seconds", type=float, default=6)
    p_rec.add_argument("--output", default="received.wav")

    p_dec = sub.add_parser("decode", help="Decode WAV audio with FFT")
    p_dec.add_argument("--input", default="received.wav")
    p_dec.add_argument("--duration", type=float, default=0.1)
    p_dec.add_argument("--bits", type=int, default=32, help="Number of bits to decode")
    p_dec.add_argument("--start", type=float, default=None,
                       help="Start time in seconds (omit to detect automatically)")
    p_dec.add_argument("--expected", default=DEFAULT_BITS,
                       help="Known sent bits for BER evaluation; use --expected '' to omit")

    args = parser.parse_args()
    if args.action == "record":
        record_audio(args.seconds, args.output)
        return

    sample_rate, audio = read_wav(args.input)
    start = args.start if args.start is not None else detect_start(audio, sample_rate)
    decoded, margins = decode_bits(audio, sample_rate, args.duration, args.bits, start)
    print(f"Detected/selected start: {start:.4f} s")
    print(f"Decoded bits: {decoded}")
    print(f"Average frequency-decision confidence: {np.mean(margins):.3f}")
    if args.expected:
        errors, ber = bit_error_rate(args.expected, decoded)
        print(f"Expected bits: {args.expected}")
        print(f"Errors: {errors}/{len(decoded)}")
        print(f"BER: {ber:.4f} ({100 * ber:.2f}%)")


if __name__ == "__main__":
    main()
