"""Student 3: direct discrete Fourier transform, implemented from its definition."""

import numpy as np


def direct_dft(samples):
    """Compute DFT without calling numpy.fft. Intended for SHORT arrays."""
    x = np.asarray(samples, dtype=complex)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("Provide a nonempty, one-dimensional signal")
    n_samples = len(x)
    result = np.zeros(n_samples, dtype=complex)
    for k in range(n_samples):
        for n in range(n_samples):
            result[k] += x[n] * np.exp(-2j * np.pi * k * n / n_samples)
    return result


def compare_with_fft(samples):
    """Return maximum absolute difference between direct DFT and NumPy FFT."""
    actual = direct_dft(samples)
    expected = np.fft.fft(samples)
    return float(np.max(np.abs(actual - expected)))


def main():
    # Small array only: direct DFT is O(N^2) and FFT is O(N log N).
    sample_rate = 8000
    count = 64
    t = np.arange(count) / sample_rate
    signal = np.sin(2 * np.pi * 1000 * t)
    error = compare_with_fft(signal)
    print(f"Number of samples: {count}")
    print(f"Maximum |DFT - FFT| difference: {error:.3e}")
    print(f"Results match: {np.allclose(direct_dft(signal), np.fft.fft(signal))}")


if __name__ == "__main__":
    main()
