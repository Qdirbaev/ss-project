"""Student 3: plot time-domain audio, frequency spectrum, and measured BER."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures even on a system without a display.
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile


def load_audio(path):
    sample_rate, samples = wavfile.read(path)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if np.issubdtype(samples.dtype, np.integer):
        info = np.iinfo(samples.dtype)
        samples = samples.astype(float) / max(abs(int(info.min)), abs(int(info.max)))
    else:
        samples = samples.astype(float)
    return sample_rate, samples


def plot_audio_and_spectrum(input_wav, start, duration, output_dir):
    """Inspect a chosen bit interval; FFT here is deliberately fast."""
    fs, audio = load_audio(input_wav)
    if start < 0 or duration <= 0:
        raise ValueError("Start must be nonnegative and duration positive")
    begin = round(start * fs)
    end = begin + round(duration * fs)
    if end > len(audio) or end <= begin:
        raise ValueError("Selected time interval falls outside the WAV")
    segment = audio[begin:end]
    t = np.arange(len(segment)) / fs + start
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(t, segment, linewidth=0.7)
    ax.set(title="Audio waveform (selected bit)", xlabel="Time (s)", ylabel="Amplitude")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "waveform.png", dpi=140)
    plt.close(fig)

    # Windowing makes the measured spectrum less sensitive to window edges.
    window = np.hanning(len(segment))
    magnitudes = np.abs(np.fft.rfft(segment * window))
    frequencies = np.fft.rfftfreq(len(segment), 1 / fs)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(frequencies, magnitudes, linewidth=1)
    ax.axvline(1000, color="tab:orange", linestyle="--", label="Bit 0: 1000 Hz")
    ax.axvline(2000, color="tab:green", linestyle="--", label="Bit 1: 2000 Hz")
    ax.set(xlim=(0, 3500), title="Magnitude spectrum (Hann window)",
           xlabel="Frequency (Hz)", ylabel="Magnitude (arbitrary units)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "spectrum.png", dpi=140)
    plt.close(fig)
    print(f"Saved {folder / 'waveform.png'} and {folder / 'spectrum.png'}")


def plot_noise_experiment(csv_path, output_path):
    """Plot measured BER only; never create fake recordings or results."""
    groups = {"quiet": [], "medium": [], "loud": []}
    with open(csv_path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if not row["trial"] or not row["ber"]:
                continue
            level = row["noise_level"].strip().lower()
            if level not in groups:
                raise ValueError(f"Unknown noise level: {level}")
            ber = float(row["ber"])
            if not 0 <= ber <= 1:
                raise ValueError("BER must be between 0 and 1")
            groups[level].append(ber)
    if not any(groups.values()):
        raise ValueError("No real measurements in CSV. Record experiments first.")
    names = [name for name, values in groups.items() if values]
    means = [100 * np.mean(groups[name]) for name in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, means)
    ax.set(title="Noise experiment: measured average BER", xlabel="Noise level",
           ylabel="Average BER (%)", ylim=(0, max(5, max(means) * 1.2)))
    for index, name in enumerate(names):
        ax.text(index, means[index] + 0.2, f"n={len(groups[name])}", ha="center")
    fig.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description="Acoustic Messenger frequency analysis")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Plot waveform and FFT spectrum")
    inspect.add_argument("--input", required=True, help="WAV file")
    inspect.add_argument("--start", type=float, default=0, help="Start of one bit (seconds)")
    inspect.add_argument("--duration", type=float, default=0.1, help="Seconds")
    inspect.add_argument("--output", default="plots")
    experiment = commands.add_parser("plot-experiment", help="Plot REAL measured BER from CSV")
    experiment.add_argument("--csv", default="noise_results.csv")
    experiment.add_argument("--output", default="plots/noise_ber.png")
    args = parser.parse_args()
    if args.command == "inspect":
        plot_audio_and_spectrum(args.input, args.start, args.duration, args.output)
    else:
        plot_noise_experiment(args.csv, args.output)


if __name__ == "__main__":
    main()
