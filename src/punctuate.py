from __future__ import annotations
from typing import List, Dict, Optional, Any, TYPE_CHECKING

# Safe type aliasing for editors/type checkers (no runtime import required)
if TYPE_CHECKING:
    from deepmultilingualpunctuation import PunctuationModel as PunctModelType  # editor-only type [web:595]
else:
    PunctModelType = Any  # at runtime, avoid referencing a possibly-missing type [web:586]

# Try runtime import (optional dependency)
try:
    from deepmultilingualpunctuation import PunctuationModel as _RuntimePunctModel  # runtime class [web:595]
    _HAS_PUNCT = True
except Exception:
    _RuntimePunctModel = None  # type: ignore[assignment]
    _HAS_PUNCT = False


def _load_model() -> Optional[PunctModelType]:
    """
    Load the punctuator if installed; return None otherwise.
    Uses a TYPE_CHECKING-safe alias to keep Pylance happy. [web:586]
    """
    if not _HAS_PUNCT:
        return None
    try:
        return _RuntimePunctModel()  # type: ignore[operator]
    except Exception:
        return None


def restore_punctuation_on_rows(
    transcript_rows: List[Dict],
    max_chars_per_row: int = 600,
) -> List[Dict]:
    """
    Restore punctuation row-by-row using a local model (., ? , ! and more).
    If the model isn't installed or fails, returns the original rows unchanged. [web:595]
    """
    model = _load_model()
    if model is None:
        return transcript_rows  # graceful no-op when package is missing [web:586]

    out: List[Dict] = []
    for row in transcript_rows:
        txt = (row.get("text") or "").strip()
        if not txt:
            out.append(dict(row))
            continue
        # Limit very long rows to keep CPU fast
        src = txt[:max_chars_per_row]
        try:
            punct = model.restore_punctuation(src)  # offline punctuation prediction [web:595]
        except Exception:
            punct = src
        new_row = dict(row)
        new_row["text"] = punct.strip()
        out.append(new_row)
    return out
