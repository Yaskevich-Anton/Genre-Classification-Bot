from __future__ import annotations
from pathlib import Path


DATASET_DIR = Path("/path/to/gtzan/genres_original").expanduser()
ARTIFACTS_DIR = Path("./artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


SAMPLE_RATE = 22050
TRACK_DURATION = 30.0
SEGMENT_SEC = 3.0
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
FMIN, FMAX = 20, SAMPLE_RATE // 2


SEED = 42

if __name__ == "__main__":
    from pprint import pprint
    print("[config] sanity-check")
    pprint({
        "DATASET_DIR": str(DATASET_DIR),
        "ARTIFACTS_DIR": str(ARTIFACTS_DIR),
        "SAMPLE_RATE": SAMPLE_RATE,
        "TRACK_DURATION": TRACK_DURATION,
        "SEGMENT_SEC": SEGMENT_SEC,
        "N_MELS": N_MELS,
        "HOP_LENGTH": HOP_LENGTH,
    })
