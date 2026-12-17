"""Chinese presentation labels for canonical MovieLens genre keys."""
from __future__ import annotations

import re

GENRE_LABELS = {
    "Action": "动作", "Adventure": "冒险", "Animation": "动画",
    "Children's": "儿童", "Comedy": "喜剧", "Crime": "犯罪",
    "Documentary": "纪录片", "Drama": "剧情", "Fantasy": "奇幻",
    "Film-Noir": "黑色电影", "Horror": "恐怖", "Musical": "歌舞",
    "Mystery": "悬疑", "Romance": "爱情", "Sci-Fi": "科幻",
    "Thriller": "惊悚", "War": "战争", "Western": "西部",
}
_GENRE_IN_TEXT = re.compile(r"(?<![A-Za-z])(?:" + "|".join(map(re.escape, GENRE_LABELS)) + r")(?![A-Za-z])")


def genre_label(key: str) -> str:
    return GENRE_LABELS.get(key, key)


def genre_list(keys, separator: str = "、") -> str:
    return separator.join(map(genre_label, keys))


def localize_reason(reason: str) -> str:
    return _GENRE_IN_TEXT.sub(lambda match: genre_label(match[0]), reason)
