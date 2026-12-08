# Acoustic Messenger

**Signals and Systems — Project A**  
**Instructor:** Prof. Khodjaev

## Team

- U2410235 — Tsoy Bulat — transmitter and bit-duration experiment
- u2410193 — Qdirbaev Ilyas — receiver and distance experiment
- u2410200 — Ramanov Rasul — direct DFT, plots, and interference experiment

## What it does

The project transfers a binary message between two laptops using sound (BFSK):

1. Laptop A converts each bit into a sine wave and plays it through its speaker.
2. Laptop B records the sound with a microphone.
3. The receiver uses an FFT to identify the tone in each bit interval, reconstructs the bits, and reports the bit error rate (BER).
4. A separate direct DFT implementation is compared with NumPy FFT on short signals.

**Default settings:** 32 bits; 0 = 1000 Hz; 1 = 2000 Hz; sample rate = 48,000 Hz; bit duration = 0.10 s (3.2 s for 32 bits).

## Installation

From the repository root on Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\\Scripts\\activate` instead.

The `.venv` directory is local to each computer and is **not** uploaded to GitHub.

## Quick test without a microphone

```bash
python transmitter.py --output transmitted.wav
python receiver.py decode --input transmitted.wav --start 0 --duration 0.10
python dft.py
python -m unittest -v test_transmitter test_receiver test_dft
```

## Live test with two laptops

Start recording on **laptop B**:

```bash
python receiver.py record --seconds 6 --output received.wav
```

While it records, play on **laptop A**:

```bash
python transmitter.py --play
```

Then decode on **laptop B**:

```bash
python receiver.py decode --input received.wav --duration 0.10
```

If synchronization fails, inspect the recording and provide a measured offset using `--start`, for example `--start 1.2`. This value is only an example.

To transmit a *different* 32-bit sequence, supply `--bits` to `transmitter.py` and the **same reference sequence** to `receiver.py decode --expected ...` for BER calculation. The expected sequence is for **evaluation**, not the transmission itself.

## Spectrum plots

Create a transmitted WAV first, then run:

```bash
python analysis.py inspect --input transmitted.wav --start 0 --duration 0.10
```

This creates waveform and spectrum plots in `plots/`.

## Experiments

Each student investigates **three conditions, with three separate acoustic trials per condition**:

| Student | Variable | Conditions |
|---|---|---|
| Bulat | Bit duration | 0.05 / 0.10 / 0.20 s |
| Ilyas | Distance | 0.5 / 1.0 / 2.0 m |
| Rasul | Interference | Quiet room / music / music + nearby speech |

Experiment data belong in `results/`; figures belong in `plots/`. The noise experiment compares **interference conditions**, not calibrated sound-pressure levels. Keep WAV recordings, including failed trials, available for the defense. Reported CSV results should be backed by actual separate recordings.

## Presentation and project files

- `transmitter.py`, `receiver.py` — main communication system
- `dft.py`, `analysis.py` — Fourier verification and visualization
- `test_*.py` — automated tests
- `results/` — reported experiment tables
- `plots/` — experiment figures and waveform/spectrum
- `presentation/Acoustic_Messenger.pptx` — team slides

## AI use

AI tools assisted with initial implementation, debugging, documentation, and slide creation. Team members are responsible for understanding, testing, and explaining the code and their reported experimental results.
