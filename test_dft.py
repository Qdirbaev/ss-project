import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from dft import direct_dft, compare_with_fft
from analysis import load_audio, plot_audio_and_spectrum


class DFTTests(unittest.TestCase):
    def test_against_numpy_fft(self):
        rng = np.random.default_rng(42)
        for n in (4, 16, 64):
            values = rng.normal(size=n)
            self.assertTrue(np.allclose(direct_dft(values), np.fft.fft(values), atol=1e-10))

    def test_constant(self):
        self.assertTrue(np.allclose(direct_dft([1, 1, 1, 1]), [4, 0, 0, 0]))

    def test_empty_array(self):
        with self.assertRaises(ValueError):
            direct_dft([])

    def test_error_small(self):
        self.assertLess(compare_with_fft([1, 2, 3, 4]), 1e-10)

    def test_wav_and_plots(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fs = 48000
            t = np.arange(4800) / fs
            audio = (20000 * np.sin(2 * np.pi * 1000 * t)).astype(np.int16)
            wavfile.write(root / "test.wav", fs, audio)
            sample_rate, mono = load_audio(root / "test.wav")
            self.assertEqual(sample_rate, fs)
            self.assertEqual(len(mono), 4800)
            plot_audio_and_spectrum(root / "test.wav", 0.0, 0.1, root / "plots")
            self.assertTrue((root / "plots" / "waveform.png").is_file())
            self.assertTrue((root / "plots" / "spectrum.png").is_file())


if __name__ == "__main__":
    unittest.main()
