"""
bot.py — чат-бот для классификации музыки по жанрам.
Загружает модель, принимает на вход трек (.wav), предсказывает жанр и даёт рекомендации.
"""

from __future__ import annotations
import json
import numpy as np
import tensorflow as tf
from pathlib import Path

from config import ARTIFACTS_DIR
from features import load_wave_fixed, segment_wave, mel_spectrogram_db, apply_norm
from recommender import recommend_for_genre


class GenreBot:
    """Класс-бот: классификация треков по жанрам + рекомендации."""

    def __init__(self, model_path: Path | str | None = None):
        self.model_path = Path(model_path) if model_path else (ARTIFACTS_DIR / "final_cnn_mels.keras")
        print(f"[bot] загружаем модель из {self.model_path}")
        self.model = tf.keras.models.load_model(self.model_path)

        # нормализация
        with open(ARTIFACTS_DIR / "norm.json") as f:
            norm = json.load(f)
        self.mean, self.std = norm["mean"], norm["std"]

        # лейблы жанров
        with open(ARTIFACTS_DIR / "label_maps.json") as f:
            lm = json.load(f)
        self.id2genre = {int(k): v for k, v in lm["id2genre"].items()}

    def _featurize(self, audio_path: str | Path) -> np.ndarray:
        """Разбивает трек на сегменты и извлекает спектрограммы."""
        y = load_wave_fixed(Path(audio_path))
        feats = [mel_spectrogram_db(seg)[..., None] for seg in segment_wave(y)]
        print(f"[bot] извлечено {len(feats)} сегментов из {audio_path}")
        X = np.stack(feats, axis=0)
        return apply_norm(X, self.mean, self.std)

    def classify(self, audio_path: str | Path, topk=3) -> list[tuple[str, float]]:
        """Возвращает top-k жанров с вероятностями."""
        X = self._featurize(audio_path)
        probs = self.model.predict(X, verbose=0).mean(axis=0)  # агрегация по сегментам
        top_idx = probs.argsort()[::-1][:topk]
        results = [(self.id2genre[i], float(probs[i])) for i in top_idx]
        print("[bot] top genres:", results)
        return results

    def respond(self, audio_path: str | Path) -> dict:
        """Основной метод: жанр + рекомендации."""
        top = self.classify(audio_path, topk=1)
        genre, score = top[0]
        recs = recommend_for_genre(genre)
        return {
            "predicted_genre": genre,
            "confidence": round(score, 4),
            "recommendations": recs,
        }


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser("GenreBot")
    parser.add_argument("--track", required=True, help="Path to an audio file (.wav)")
    parser.add_argument("--model", default=str(ARTIFACTS_DIR / "final_cnn_mels.keras"),
                        help="Path to saved Keras model (optional)")
    args = parser.parse_args()

    mpath = Path(args.model)
    if not mpath.exists():
        print(f"[error] model not found: {mpath}\n       обучи её командой: python trainer.py")
        sys.exit(1)

    for p in (ARTIFACTS_DIR / "norm.json", ARTIFACTS_DIR / "label_maps.json"):
        if not p.exists():
            print(f"[error] artifact not found: {p}\n       запусти обучение: python trainer.py")
            sys.exit(1)

    bot = GenreBot(model_path=mpath)
    out = bot.respond(args.track)
    print(json.dumps(out, ensure_ascii=False, indent=2))
