"""
multilingual-normalizer
=======================
Audio-guided multilingual speech number normalizer.

Given a (audio, text) pair, converts written numbers in the text to the
spoken form as heard in the audio. Uses CTC scoring with Meta's MMS model
(1,107+ languages) to discriminate between multiple valid verbalizations.

Quick start
-----------
    from normalizer import NumberNormalizer
    import soundfile as sf

    normalizer = NumberNormalizer()

    # With audio guidance
    audio, sr = sf.read("speech.wav", dtype="float32")
    result = normalizer.normalize(audio, "pay $31 today", lang="en", sample_rate=sr)
    print(result.normalized_text)

    # Text-only (uses the first candidate)
    text = normalizer.normalize_text_only("he was born in 1984", lang="en")
    print(text)
"""

from .pipeline import NumberNormalizer, NormalizationResult, SpanDecision
from .detector import detect, NumberSpan, NumberType
from .candidates import generate_candidates
from .language_utils import get_mms_lang, get_num2words_lang

__all__ = [
    "NumberNormalizer",
    "NormalizationResult",
    "SpanDecision",
    "detect",
    "NumberSpan",
    "NumberType",
    "generate_candidates",
    "get_mms_lang",
    "get_num2words_lang",
]
