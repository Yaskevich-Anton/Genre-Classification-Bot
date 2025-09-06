#  Genre Classification Bot

Этот проект реализует чат-бота, который классифицирует музыкальные треки по жанрам и выдает рекомендации пользователю.

## Возможности
- Принимает на вход **.wav** и **.mp3** файлы.
- Классифицирует трек по жанру (CNN на мел-спектрограммах).
- Выдает рекомендации в зависимости от жанра:
  - Рок → похожие группы
  - Поп → популярные исполнители
  - Хип-хоп → артисты/плейлисты
  - Классика → факты о композиторах
  - Джаз → расслабляющий плейлист
  - Электро → фестивали и диджеи

##  Установка
```bash
git clone <repo-url>
cd project
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
.venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

> Для MP3 необходим `ffmpeg`:
```bash
brew install ffmpeg        # Mac
sudo apt-get install ffmpeg # Linux
```

##  Структура проекта
- `bot.py` — основной бот (классификация + рекомендации)
- `features.py` — извлечение признаков (мел-спектрограммы, нормализация)
- `recommender.py` — логика рекомендаций
- `config.py` — пути и общие настройки
- `artifacts/` — обученная модель и нормализационные параметры

## ️ Использование
Классификация трека:
```bash
python bot.py --track path/to/track.mp3
```

Пример вывода:
```json
{
  "predicted_genre": "rock",
  "confidence": 0.8421,
  "recommendations": [
    "Pink Floyd",
    "Led Zeppelin",
    "The Rolling Stones"
  ]
}
```

## Примечания
- Модель обучалась на датасете **GTZAN** (10 жанров).
- Для реальных проектов можно заменить модель на HuggingFace/Transformers.
