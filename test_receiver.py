import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.io import wavfile
from receiver import (decode_bits, bit_error_rate, detect_start, read_wav, SAMPLE_RATE)

BITS = "10110010101100101100101011001010"


def make_signal(bits=BITS, duration=0.1):
    n = round(SAMPLE_RATE * duration)
    t = np.arange(n) / SAMPLE_RATE
    return np.concatenate([np.sin(2 * np.pi * (1000 if bit == '0' else 2000) * t)
                           for bit in bits])


class ReceiverTests(unittest.TestCase):
    def test_decode_clean(self):
        decoded, _ = decode_bits(make_signal(), SAMPLE_RATE)
        self.assertEqual(decoded, BITS)

    def test_decode_noise(self):
        signal = make_signal() + np.random.default_rng(123).normal(0, 0.15, 153600)
        decoded, _ = decode_bits(signal, SAMPLE_RATE)
        self.assertEqual(decoded, BITS)

    def test_start_detection_with_silence(self):
        audio = np.r_[np.zeros(round(0.5*SAMPLE_RATE)), make_signal(), np.zeros(SAMPLE_RATE)]
        start = detect_start(audio, SAMPLE_RATE)
        self.assertLess(abs(start - 0.5), 0.02)
        decoded, _ = decode_bits(audio, SAMPLE_RATE, start=start)
        self.assertEqual(decoded, BITS)

    def test_ber(self):
        self.assertEqual(bit_error_rate("1010", "1110"), (1, 0.25))

    def test_read_wav(self):
        with TemporaryDirectory() as d:
            target = Path(d) / "sample.wav"
            wavfile.write(target, SAMPLE_RATE, np.asarray(make_signal()*32767, dtype=np.int16))
            fs, audio = read_wav(target)
            self.assertEqual(fs, SAMPLE_RATE)
            decoded, _ = decode_bits(audio, fs)
            self.assertEqual(decoded, BITS)


if __name__ == '__main__':
    unittest.main()
