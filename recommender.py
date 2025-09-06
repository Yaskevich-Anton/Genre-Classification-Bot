from __future__ import annotations
import random


# Simple, evergreen, content-agnostic suggestions. Adjust to your taste.
RECS = {
    "rock": {
        "artists": ["Foo Fighters", "Muse", "Arctic Monkeys", "Led Zeppelin"],
        "tracks": ["Muse – Hysteria", "Arctic Monkeys – Do I Wanna Know?", "Led Zeppelin – Immigrant Song"],
        "blurb": "Гитарные риффы и энергичный драйв."
    },
    "pop": {
        "artists": ["Dua Lipa", "Taylor Swift", "The Weeknd", "Ariana Grande"],
        "tracks": ["The Weeknd – Blinding Lights", "Dua Lipa – Levitating"],
        "blurb": "Хуки, мелодичность и радиофрендли звук."
    },
    "hiphop": {
        "artists": ["Kendrick Lamar", "J. Cole", "Drake", "Travis Scott"],
        "playlists": ["Hip-Hop Vibes", "Lo‑Fi Beats", "00s Hip‑Hop Classics"],
        "blurb": "Биты, флоу и панчлайны."
    },
    "classical": {
    "facts": [
        "Людвиг ван Бетховен продолжал сочинять музыку даже после потери слуха.",
        "Моцарт написал более 600 произведений за свою короткую жизнь.",
        "Бах систематизировал контрапункт и оказал влияние на поколения композиторов."
    ],
    "blurb": "Оркестровые формы, гармония и вечная классика."
    },
    "jazz": {
        "playlists": ["Evening Jazz", "Smooth Jazz Lounge", "Coffee & Jazz"],
        "artists": ["Miles Davis", "John Coltrane", "Bill Evans", "Ella Fitzgerald"],
        "blurb": "Импровизация, свинг и тёплый тембр."
    },
    "electronic": {
        "djs": ["Carl Cox", "Armin van Buuren", "Charlotte de Witte", "David Guetta"],
        "festivals": ["Tomorrowland", "Ultra Music Festival", "Creamfields"],
        "blurb": "Синтезаторы, грув и клубная энергия."
    },
}


GENRE_ALIASES = {
"metal": "rock",
"blues": "rock",
"disco": "pop",
"reggae": "pop",
"country": "pop",
"electro": "electronic",
"edm": "electronic",
"hip-hop": "hiphop",
}




def _norm_genre(g: str) -> str:
    g = g.lower()
    return GENRE_ALIASES.get(g, g)




def recommend_for_genre(genre: str, k_artists=3) -> dict:
    g = _norm_genre(genre)
    rec = RECS.get(g, {})
    out = {"genre": genre, "blurb": rec.get("blurb", "").strip()}
    if "artists" in rec:
        out["artists"] = random.sample(rec["artists"], k=min(k_artists, len(rec["artists"])) )
    if "tracks" in rec:
        out["tracks"] = rec["tracks"][:3]
    if "playlists" in rec:
        out["playlists"] = rec["playlists"][:2]
    if "djs" in rec:
        out["djs"] = rec["djs"][:3]
    if "festivals" in rec:
        out["festivals"] = rec["festivals"][:3]
    if "facts" in rec:
        out["facts"] = random.sample(rec["facts"], k=1)
    return out