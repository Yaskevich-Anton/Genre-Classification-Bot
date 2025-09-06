from __future__ import annotations
import math, json
from pathlib import Path
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from pydub import AudioSegment
import audioread

from config import (
DATASET_DIR, SAMPLE_RATE, TRACK_DURATION, SEGMENT_SEC,
N_FFT, HOP_LENGTH, N_MELS, FMIN, FMAX, SEED
)


TARGET_SAMPLES_PER_SEG = int(SAMPLE_RATE * SEGMENT_SEC)
TARGET_FRAMES_PER_SEG = int(math.ceil(TARGET_SAMPLES_PER_SEG / HOP_LENGTH))




def list_wav_files_by_genre(root: Path) -> list[tuple[Path, str, str]]:
    items = []
    for genre_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        genre = genre_dir.name
        for wav in sorted(genre_dir.glob("*.wav")):
            if wav.name == "jazz.00054.wav":
                continue
        items.append((wav, genre, wav.stem))
    if not items:
        raise RuntimeError(f"No .wav files found under {root}")
    return items

def split_by_files(items: list[tuple[Path, str, str]], test_size=0.15, val_size=0.15, seed=SEED):
    paths, genres, track_ids = zip(*items)
    genres = np.array(genres)
    X_tv, X_te, y_tv, y_te = train_test_split(
    items, genres, test_size=test_size, stratify=genres, random_state=seed)
    genres_tv = np.array([g for _, g, _ in X_tv])
    X_tr, X_va, y_tr, y_va = train_test_split(
    X_tv, genres_tv, test_size=val_size/(1.0 - test_size), stratify=genres_tv, random_state=seed
    )
    return X_tr, X_va, X_te

def load_wave_fixed(path: Path, sr=SAMPLE_RATE, target_secs=TRACK_DURATION) -> np.ndarray:
    """
    Загружает аудио (wav/mp3/и др.), приводит к моно@sr и фиксированной длине target_secs:
    - если короче: паддинг нулями,
    - если длиннее: центр-crop.
    """
    y = safe_load_audio(path, sr=sr)

    target_len = int(sr * target_secs)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    elif len(y) > target_len:
        start = (len(y) - target_len) // 2
        y = y[start:start + target_len]
    return y.astype(np.float32, copy=False)


def segment_wave(y: np.ndarray, sr=SAMPLE_RATE, seg_sec=SEGMENT_SEC) -> list[np.ndarray]:
    seg_len = int(sr * seg_sec)
    out = []
    for i in range(0, len(y), seg_len):
        s = y[i:i+seg_len]
        if len(s) < seg_len:
            s = np.pad(s, (0, seg_len - len(s)))
        out.append(s)
    return out

def mel_spectrogram_db(y: np.ndarray, sr=SAMPLE_RATE) -> np.ndarray:
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX, power=2.0
    )
    S_db = librosa.power_to_db(S, ref=np.max).astype(np.float32) # [n_mels, T]
    T = S_db.shape[1]
    if T < TARGET_FRAMES_PER_SEG:
        S_db = np.pad(S_db, ((0,0), (0, TARGET_FRAMES_PER_SEG - T)))
    elif T > TARGET_FRAMES_PER_SEG:
        S_db = S_db[:, :TARGET_FRAMES_PER_SEG]
    return S_db

def build_label_maps(items: list[tuple[Path,str,str]]):
    genres = sorted({g for _, g, _ in items})
    g2i = {g:i for i,g in enumerate(genres)}
    i2g = {i:g for g,i in g2i.items()}
    return g2i, i2g

def extract_dataset(file_list: list[tuple[Path,str,str]], genre2id: dict[str,int]) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for path, genre, _tid in file_list:
        try:
            yw = load_wave_fixed(path)
            for seg in segment_wave(yw):
                S_db = mel_spectrogram_db(seg) # [n_mels, T]
                X.append(S_db[..., None])
                y.append(genre2id[genre])
        except Exception as e:
            print(f"[skip] {path.name}: {e}")
    X = np.stack(X, axis=0)
    y = np.array(y, dtype=np.int64)
    return X, y

def compute_norm_stats(X_train: np.ndarray) -> tuple[float,float]:
    mean = float(X_train.mean())
    std = float(X_train.std() + 1e-8)
    return mean, std

def apply_norm(X: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (X - mean) / std

def safe_load_audio(path: Path, sr: int) -> np.ndarray:
    """
    Надёжно загружает аудио в моно @sr, поддерживает WAV/MP3 (и др. через ffmpeg).
    1) Пытается librosa.load (через audioread)
    2) Если не удалось, читает через pydub+ffmpeg и конвертирует в ndarray float32 [-1..1]
    """
    p = Path(path)
    # 1) пробуем librosa (быстро, без лишних зависимостей)
    try:
        y, _ = librosa.load(str(p), sr=sr, mono=True)
        if y is not None and len(y) > 0:
            return y.astype(np.float32)
    except Exception as e:
        # оставим тихо, попробуем pydub
        pass

    # 2) fallback на pydub (+ffmpeg)
    try:
        audio = AudioSegment.from_file(str(p))  # формат определяется по расширению/медиасигнатуре
        # преобразуем к целевому sample rate и моно
        audio = audio.set_frame_rate(sr).set_channels(1)
        samples = np.array(audio.get_array_of_samples())

        # pydub возвращает ints (обычно int16/24/32). Нормируем в float32 [-1,1]
        # автоопределим максимум по типу
        dtype = samples.dtype
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            y = samples.astype(np.float32) / max(1, float(max(abs(info.min), info.max)))
        else:
            y = samples.astype(np.float32)
        return y
    except Exception as e:
        raise RuntimeError(f"Failed to load audio: {p}\n"
                           f"Make sure ffmpeg is installed and path is correct.\nOriginal error: {e}")
