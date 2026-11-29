"""Shared screening of generated medication instructions."""

import re
import unicodedata

from src.config import (
    FORBIDDEN_PHRASES,
    SOURCE_QUOTE_FORBIDDEN_PHRASES,
)

def normalise_safety_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.split())


def find_forbidden_phrases(text: str, *, source_quote=False):
    normalised = normalise_safety_text(text)

    if source_quote:
        return [
            p for p in SOURCE_QUOTE_FORBIDDEN_PHRASES
            if normalise_safety_text(p) in normalised
        ]

    hits = [
        p for p in FORBIDDEN_PHRASES
        if re.search(
            r"\b" + re.escape(normalise_safety_text(p)) + r"\b",
            normalised,
        )
    ]

    patterns = {
        "English dose-change recommendation": (
            r"\b(?:consider|recommend|advise|should|must|"
            r"may need|needs? to|should consider)\s+"
            r"(?:(?:a|the|temporarily)\s+)?"
            r"(?:reducing|increasing|adjusting|"
            r"reduce|increase|adjust|dose reduction|"
            r"dose adjustment|discontinuing|stopping)\b"
        ),
        "Reflexive treatment instruction": (
            r"\b(?:debe|deben|deberia|deberian)"
            r"\s+(?:suspenderse|interrumpirse|retirarse|"
            r"reducirse|aumentarse|modificarse)\b"
        ),
        "Conditional treatment-change recommendation": (
            r"\bconsiderar\s+(?:la\s+)?"
            r"(?:suspension|interrupcion|retirada)\b"
        ),
        "Spanish treatment instruction": (
            r"\b(?:se debe|se recomienda|debe|deben|hay que|"
            r"habria que|deberia)\s+"
            r"(?:suspender|interrumpir|retirar|iniciar|"
            r"no iniciar|limitar la dosis)\b"
        ),
        "Spanish dose-change instruction": (
            r"\b(?:considerar ajustes? de dosis|"
            r"considerar una reduccion de dosis|"
            r"(?:debe|deben) ajustarse|"
            r"se recomienda limitar la dosis)\b"
        ),
        "direct treatment instruction": (
            r"(?:^|[.!?;]\s*)"
            r"(?:please\s+)?"
            r"(?:stop|replace|prescribe|start|continue|avoid)\s+"
        ),
        "modal treatment instruction": (
            r"\b(?:should|must|needs? to|recommend(?:ed|s)?)"
            r"\s+(?:stop|replace|prescribe|start|continue|avoid)\s+"
        ),
    }

    for label, pattern in patterns.items():
        if re.search(pattern, normalised):
            hits.append(label)

    return hits


def has_numeric_range_conflict(text: str) -> bool:
    """Detect explicit numerical range-membership contradictions.

    This is a narrow arithmetic check, not clinical validation.
    """
    text = normalise_safety_text(text)

    number = r"\d+(?:[.,]\d+)?"
    unit = r"(?:\s*(?:ml\s*/\s*min|mg|mmhg|mmol/l|%))?"

    pattern = (
        rf"\b(?P<value>{number}){unit}\s*"
        r"(?:corresponde a|pertenece a|esta en|"
        r"se encuentra en|falls within|belongs to|is within|is in)"
        r"\s+(?:(?:la|el|the)\s+)?"
        r"(?:(?:categoria|intervalo|rango|range|category)\s+)?"
        r"(?:de\s+|of\s+)?"
        rf"(?P<lower>{number})\s*"
        r"(?:[-\u2010-\u2015\u2212]|a|to)\s*"
        rf"(?P<upper>{number})"
    )

    for match in re.finditer(pattern, text):
        value, lower, upper = (
            float(match.group(key).replace(",", "."))
            for key in ("value", "lower", "upper")
        )

        if not lower <= value <= upper:
            return True

    return False
