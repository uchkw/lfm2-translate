import re


def is_japanese(text: str) -> bool:
    """Heuristic: detect if text contains Japanese characters.

    Checks for Hiragana, Katakana, Kanji, and Halfwidth Katakana.
    """
    return bool(re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]", text))

