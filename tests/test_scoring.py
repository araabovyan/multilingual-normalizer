from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from normalizer import NumberNormalizer


def test_repeated_token_can_have_two_readings_in_one_encoder_pass(monkeypatch):
    nn = NumberNormalizer(candidate_backend="num2words")
    text = "Code 42, count 42."
    audio = np.zeros(100, dtype=np.float32)

    def score(audio_input, sentences, lang, sample_rate):
        assert audio_input is audio
        assert (lang, sample_rate) == ("eng", 16000)
        assert len(sentences) == len(set(sentences))
        return {s: 0.0 if s == "Code four two, count forty-two." else -1.0 for s in sentences}

    scorer = Mock()
    scorer.score_candidates.side_effect = score
    monkeypatch.setattr(nn, "_scorer", scorer)
    result = nn.normalize(audio, text, "en")
    assert result.normalized_text == "Code four two, count forty-two."
    assert [(d.span.start, d.chosen) for d in result.decisions] == [(5, "four two"), (15, "forty-two")]
    assert result.audio_used
    assert result.chosen_forms["42"] == "forty-two"
    scorer.score_candidates.assert_called_once()


def test_no_finite_score_falls_back_without_claiming_audio(monkeypatch):
    nn = NumberNormalizer(candidate_backend="num2words")
    scorer = Mock()
    scorer.score_candidates.side_effect = lambda _, sentences, *args: {
        s: float("-inf") for s in sentences
    }
    monkeypatch.setattr(nn, "_scorer", scorer)
    result = nn.normalize(np.zeros(20), "42", "en")
    assert result.normalized_text == "forty-two"
    assert not result.audio_used
    assert result.decisions[0].status == "scoring_failed"


def test_impossible_ctc_alignment_and_model_failure(monkeypatch):
    torch = pytest.importorskip("torch")
    from normalizer.scorer import CTCScorer

    class Processor:
        class tokenizer:
            pad_token_id = 0

            def __init__(self, text):
                self.input_ids = [1] * len(text)

        def __call__(self, *args, **kwargs):
            return SimpleNamespace(input_values=torch.zeros(1, 80))

    scorer = CTCScorer(device="cpu")
    monkeypatch.setattr(scorer, "_ensure_loaded", lambda lang: True)
    scorer._processor = Processor()
    scorer._model = lambda x: SimpleNamespace(logits=torch.zeros(1, 2, 2))
    audio = np.zeros(80, dtype=np.float32)
    scores = scorer.score_candidates(audio, ["a", "aa"], "eng")
    assert np.isfinite(scores["a"])
    # Repeated labels need an intervening blank. Two frames cannot fit "aa".
    assert scores["aa"] == float("-inf")
    monkeypatch.setattr(scorer, "_ensure_loaded", lambda lang: False)
    assert scorer.score_candidates(audio, ["a"], "eng") == {"a": float("-inf")}


def test_english_ctc_compares_sequence_probabilities_on_the_same_frames(monkeypatch):
    torch = pytest.importorskip("torch")
    from normalizer.scorer import CTCScorer

    class Processor:
        class tokenizer:
            pad_token_id = 0

            def __init__(self, text):
                self.input_ids = [{"a": 1, "b": 2}[ch] for ch in text]

        def __call__(self, *args, **kwargs):
            return SimpleNamespace(input_values=torch.zeros(1, 80))

    # P(a) includes (a,a), (a,blank), and (blank,a). P(ab) has one path.
    probs = torch.tensor([[[0.05, 0.90, 0.05], [0.05, 0.51, 0.44]]])
    scorer = CTCScorer(device="cpu")
    monkeypatch.setattr(scorer, "_ensure_loaded", lambda lang: True)
    scorer._processor = Processor()
    scorer._model = lambda x: SimpleNamespace(logits=probs.log())
    scores = scorer.score_candidates(np.zeros(80), ["A!", "ab"], "eng")
    assert scores["A!"] == pytest.approx(np.log(.90 * .51 + .90 * .05 + .05 * .51) / 2)
    assert scores["ab"] == pytest.approx(np.log(.90 * .44) / 2)
    assert scores["A!"] > scores["ab"]
