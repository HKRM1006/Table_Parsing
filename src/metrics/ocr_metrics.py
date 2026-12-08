"""Cell-level OCR error metrics (CER and WER)."""

import unicodedata

from rapidfuzz.distance import Levenshtein


def _normalize(text: str, lowercase: bool, ignore_diacritics: bool) -> str:
    text = unicodedata.normalize("NFC", text)
    if ignore_diacritics:
        text = unicodedata.normalize(
            "NFC",
            "".join(
                char
                for char in unicodedata.normalize("NFD", text)
                if unicodedata.category(char) != "Mn"
            ),
        )
    return " ".join((text.lower() if lowercase else text).split())


def ocr_metrics(
    pred: str, gt: str, *, lowercase: bool = False, ignore_diacritics: bool = False
) -> dict[str, float]:
    pred = _normalize(pred, lowercase, ignore_diacritics)
    gt = _normalize(gt, lowercase, ignore_diacritics)
    words = gt.split()
    return {
        "cer": Levenshtein.distance(pred, gt) / max(1, len(gt)),
        "wer": Levenshtein.distance(pred.split(), words) / max(1, len(words)),
    }
