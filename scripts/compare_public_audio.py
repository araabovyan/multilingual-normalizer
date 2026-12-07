"""Compare English number normalizers on the original LibriTTS and LJ Speech distributions."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import librosa
import soundfile as sf
import torch
from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.normalize_with_audio import NormalizerWithAudio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from normalizer import NumberNormalizer


class Sample(NamedTuple):
    id: str
    written: str
    reference: str
    wav: Path


def samples(corpus: str, root: Path, split: str = "test-clean") -> Iterator[Sample]:
    if corpus == "libritts":
        for path in (root / split).rglob("*.original.txt"):
            stem = path.name.removesuffix(".original.txt")
            reference = path.with_name(stem + ".normalized.txt")
            yield Sample(
                stem,
                path.read_text(encoding="utf-8").strip(),
                reference.read_text(encoding="utf-8").strip(),
                path.with_name(stem + ".wav"),
            )
    else:
        for line in (root / "metadata.csv").read_text(encoding="utf-8").splitlines():
            stem, written, reference = line.split("|")
            yield Sample(stem, written, reference, root / "wavs" / (stem + ".wav"))


def words(text: str) -> list[str]:
    # Ignore typography but retain all words, their order, and unexpanded digits.
    text = text.casefold().replace("’", "'").replace("'", "")
    return re.findall(r"[^\W_]+", text)


@torch.inference_mode()
def greedy_transcript(scorer, audio):
    # Use the same English adapter and logits model for the ASR + CER baseline.
    processor = scorer._processor
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    ids = scorer._model(inputs.input_values).logits.argmax(dim=-1)
    return processor.batch_decode(ids)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=["libritts", "ljspeech"])
    parser.add_argument("root", type=Path, help="Extracted LibriTTS or LJSpeech-1.1 directory")
    parser.add_argument("out", type=Path, help="Per-utterance results (.jsonl)")
    parser.add_argument("--model", default="facebook/mms-1b-all", help="Model ID or local snapshot")
    parser.add_argument("--split", choices=["test-clean", "dev-clean"], default="test-clean",
                        help="LibriTTS partition (default: test-clean)")
    args = parser.parse_args()
    if args.corpus != "libritts" and args.split != "test-clean":
        parser.error("--split is only available for LibriTTS")

    rows = list(samples(args.corpus, args.root, args.split))
    eligible = [
        s for s in rows
        if re.search("[0-9]", s.written) and s.reference.strip()
        and not re.search("[0-9]", s.reference)
    ]
    if not eligible:
        parser.error("No eligible pairs found. Check the extracted corpus directory.")
    selected = sorted(eligible, key=lambda s: hashlib.sha256(s.id.encode()).digest())[:100]
    print(f"{len(rows)} source rows, {len(eligible)} eligible, {len(selected)} selected", flush=True)

    cache = str(ROOT / "nemo_cache")
    merged = NumberNormalizer(
        candidate_backend="nemo", device="cpu", model_name=args.model, nemo_cache_dir=cache
    )
    rules = NumberNormalizer(candidate_backend="num2words")
    deterministic = Normalizer(input_case="cased", lang="en", cache_dir=cache)
    assisted = NormalizerWithAudio(input_case="cased", lang="en", cache_dir=cache)
    scorer = merged._get_scorer()
    if not scorer._ensure_loaded("eng"):
        raise RuntimeError("MMS English model/adapter unavailable")

    totals = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as output:
        for sample in selected:
            audio, sr = sf.read(sample.wav, dtype="float32")
            if audio.ndim != 1:
                raise ValueError(f"Expected mono audio for {sample.id}")
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            asr = greedy_transcript(scorer, audio)
            det = deterministic.normalize(sample.written, verbose=False, punct_post_process=True)
            # NeMo returns a set if pred_text is empty. Use its deterministic reading then.
            cer = assisted.normalize(sample.written, n_tagged=30, pred_text=asr) if asr.strip() else det
            ctc = merged.normalize(audio, sample.written, "en", 16000)
            predictions = {
                "num2words_rules": rules.normalize_text_only(sample.written, "en"),
                "nemo_deterministic": det,
                "nemo_asr_cer": cer,
                "merged_first": merged.normalize_text_only(sample.written, "en"),
                "merged_ctc": ctc.normalized_text,
            }
            reference_words = words(sample.reference)
            correct = {name: words(pred) == reference_words for name, pred in predictions.items()}
            for name, match in correct.items():
                totals[name] = totals.get(name, 0) + match
            record = {
                "id": sample.id,
                "audio": str(sample.wav.relative_to(args.root)),
                "written": sample.written,
                "reference": sample.reference,
                "greedy_asr": asr,
                "predictions": predictions,
                "correct": correct,
                "statuses": [d.status for d in ctc.decisions],
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    main()
