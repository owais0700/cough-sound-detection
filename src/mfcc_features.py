"""
MFCC feature extraction for cough sound analysis.

MFCCs (Mel-Frequency Cepstral Coefficients) summarise the shape of a
sound's frequency spectrum on the mel scale, which matches how humans
perceive pitch. They turn a raw audio waveform into a compact set of
numbers that a machine-learning classifier can learn from.

This module is the feature-extraction stage of the project:
  1. Load a .wav file at a fixed sample rate (16 kHz).
  2. Extract MFCCs frame by frame using Librosa.
  3. Summarise each coefficient (mean + std over time) into one
     fixed-length feature vector per recording.

Usage:
    python src/mfcc_features.py recording.wav
    python src/mfcc_features.py recording.wav --n-mfcc 20
"""

import argparse
import os
import sys


def extract_mfcc(audio_path, n_mfcc=13, sample_rate=16000):
    """Return the MFCC matrix for an audio file.

    Shape: (n_mfcc, number_of_frames). Each column is one short
    time frame of the recording.
    """
    import librosa

    # sr=sample_rate resamples every file to the same rate so that
    # features from different recordings are comparable.
    signal, sr = librosa.load(audio_path, sr=sample_rate)
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc)
    return mfcc


def summarise_mfcc(mfcc):
    """Collapse an MFCC matrix into one feature vector.

    Recordings have different lengths, so they produce different
    numbers of frames. Taking the mean and standard deviation of
    each coefficient over time gives a fixed-length vector
    (2 * n_mfcc values) that a classifier can use.
    """
    import numpy as np

    means = mfcc.mean(axis=1)
    stds = mfcc.std(axis=1)
    return np.concatenate([means, stds])


def main():
    parser = argparse.ArgumentParser(
        description="Extract MFCC features from a .wav file"
    )
    parser.add_argument("audio", help="path to a .wav audio file")
    parser.add_argument(
        "--n-mfcc",
        type=int,
        default=13,
        help="number of MFCC coefficients to extract (default: 13)",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.audio):
        print(f"File not found: {args.audio}", file=sys.stderr)
        return 1

    try:
        import librosa  # noqa: F401
    except ImportError:
        print(
            "Librosa is not installed, so MFCC extraction cannot run yet.\n"
            "Install the dependencies with:\n"
            "    pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    mfcc = extract_mfcc(args.audio, n_mfcc=args.n_mfcc)
    features = summarise_mfcc(mfcc)

    print(f"File              : {args.audio}")
    print(f"MFCC matrix shape : {mfcc.shape} "
          f"({mfcc.shape[0]} coefficients x {mfcc.shape[1]} frames)")
    print(f"Feature vector    : {len(features)} values "
          f"(mean + std of each coefficient)")
    print()
    for i in range(args.n_mfcc):
        print(f"  MFCC {i + 1:>2}: mean = {features[i]:8.2f}   "
              f"std = {features[args.n_mfcc + i]:8.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
