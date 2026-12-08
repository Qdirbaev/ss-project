"""Student 1: BFSK sound transmitter for Acoustic Messenger."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

SAMPLE_RATE = 48_000
BIT_DURATION = 0.1
FREQ_0 = 1_000
FREQ_1 = 2_000
DEFAULT_MESSAGE = "10110010101100101100101011001010"


def validate_message(bits: str) -> None:
    if len(bits) < 32 or any(bit not in "01" for bit in bits):
        raise ValueError("Message must contain at least 32 binary digits (0 or 1).")


def generate_tone(bit: str, duration: float = BIT_DURATION) -> np.ndarray:
    """Generate one normalized BFSK bit interval."""
    if bit not in ("0", "1"):
        raise ValueError("Bit must be 0 or 1.")
    if duration <= 0:
        raise ValueError("Bit duration must be positive.")
    count = round(SAMPLE_RATE * duration)
    if count < 1:
        raise ValueError("Duration is too short.")
    t = np.arange(count) / SAMPLE_RATE
    freq = FREQ_0 if bit == "0" else FREQ_1
    return np.sin(2 * np.pi * freq * t)


def generate_message(bits: str, duration: float = BIT_DURATION) -> np.ndarray:
    """Concatenate one fixed-length waveform for each bit."""
    validate_message(bits)
    return np.concatenate([generate_tone(bit, duration) for bit in bits])


def save_wav(signal: np.ndarray, path: str) -> None:
    """Save normalized float samples as mono 16-bit PCM WAV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    samples = np.round(np.clip(signal, -1, 1) * 32767).astype(np.int16)
    wavfile.write(str(target), SAMPLE_RATE, samples)


def play_signal(signal: np.ndarray) -> None:
    """Play through the default sound output device."""
    import sounddevice as sd
    sd.play(signal, samplerate=SAMPLE_RATE)
    sd.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description="Acoustic Messenger BFSK transmitter")
    parser.add_argument("--bits", default=DEFAULT_MESSAGE, help="32+ binary digits")
    parser.add_argument("--duration", type=float, default=BIT_DURATION, help="Seconds per bit")
    parser.add_argument("--output", default="transmitted.wav", help="Output WAV path")
    parser.add_argument("--play", action="store_true", help="Play generated audio")
    args = parser.parse_args()

    signal = generate_message(args.bits, args.duration)
    save_wav(signal, args.output)
    print(f"Bits: {args.bits}")
    print(f"Samples: {len(signal)}")
    print(f"Duration: {len(signal) / SAMPLE_RATE:.3f} seconds")
    print(f"WAV saved: {args.output}")
    if args.play:
        play_signal(signal)


if __name__ == "__main__":
    main()
