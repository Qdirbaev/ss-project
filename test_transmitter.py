import unittest
import numpy as np
from transmitter import (
    DEFAULT_MESSAGE, SAMPLE_RATE, generate_tone,
    generate_message, validate_message,
)


class TestTransmitter(unittest.TestCase):
    def test_bit_length(self):
        self.assertEqual(len(generate_tone("0")), 4800)

    def test_message_length(self):
        signal = generate_message(DEFAULT_MESSAGE)
        self.assertEqual(len(signal), 32 * 4800)

    def test_zero_frequency(self):
        signal = generate_tone("0")
        frequencies = np.fft.rfftfreq(len(signal), 1 / SAMPLE_RATE)
        self.assertEqual(frequencies[np.argmax(abs(np.fft.rfft(signal)))], 1000)

    def test_one_frequency(self):
        signal = generate_tone("1")
        frequencies = np.fft.rfftfreq(len(signal), 1 / SAMPLE_RATE)
        self.assertEqual(frequencies[np.argmax(abs(np.fft.rfft(signal)))], 2000)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            validate_message("10102")


if __name__ == "__main__":
    unittest.main()
