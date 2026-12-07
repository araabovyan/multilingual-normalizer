#!/usr/bin/env python3
"""
Evaluate the NumberNormalizer pipeline on a labeled JSONL manifest.

Each sample is run through the audio-guided pipeline and the output is compared
to the ground_truth field.  Two metrics are reported:

  Exact-match accuracy (primary)  — did the pipeline pick the correct spoken form?
  Word Error Rate      (secondary) — how many words differ on misses?

A JSONL detail file is written alongside the evaluation (--out flag, default:
eval_details.jsonl next to the data file).  Each line contains the full
candidate list and CTC score for every detected number span in that sample.

Usage
-----
    python scripts/eval_on_samples.py --data MANIFEST --audio-dir AUDIO_ROOT --out RESULTS
    python scripts/eval_on_samples.py --text-only --data MANIFEST --out RESULTS
"""

from __future__ import annotations

import argparse
import json
import math
from time import perf_counter
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from normalizer.pipeline import NumberNormalizer  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "samples_with_audio.jsonl"
_DEFAULT_NEMO_CACHE = str(ROOT / "nemo_cache")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_audio(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


def wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate using edit distance."""
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    n = len(ref)
    if n == 0:
        return 0.0
    # DP table: d[i][j] = edit distance for ref[:i], hyp[:j]
    d = list(range(len(hyp) + 1))
    for i in range(1, n + 1):
        prev = d[:]
        d[0] = i
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + cost)
    return d[len(hyp)] / n


def normalise(text: str) -> str:
    """Case-fold and collapse whitespace for comparison."""
    return " ".join(text.lower().split())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate normalizer on labeled samples.")
    parser.add_argument(
        "--data",
        help="Path to a JSONL manifest (text-only default: data/samples_with_audio.jsonl)",
    )
    parser.add_argument(
        "--audio-dir",
        default=str(ROOT),
        help="Root directory that audio_filepath values are relative to (default: project root)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "Path for the per-sample JSONL detail file.  "
            "Defaults to eval_details.jsonl next to the --data file."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=["num2words", "nemo"],
        default="nemo",
        help="Candidate generation backend (default: nemo)",
    )
    parser.add_argument(
        "--nemo-cache-dir",
        default=_DEFAULT_NEMO_CACHE,
        metavar="DIR",
        help=(
            "Directory for NeMo compiled grammar cache "
            f"(default: {_DEFAULT_NEMO_CACHE}). "
            "Re-using the cache avoids ~8 min grammar compilation on first run."
        ),
    )
    parser.add_argument("--model", default="facebook/mms-1b-all",
                        help="CTC model ID or path to a cached MMS snapshot")
    parser.add_argument("--text-only", action="store_true", help="Evaluate the first candidate without audio")
    args = parser.parse_args()

    if args.data is None and not args.text_only:
        parser.error("Audio evaluation requires --data with a manifest for your recordings. "
                     "For the public benchmark, see docs/benchmarks/public-audio.md.")
    data_path = Path(args.data) if args.data is not None else DEFAULT_DATA
    audio_root = Path(args.audio_dir)
    out_path = Path(args.out) if args.out else data_path.parent / "eval_details.jsonl"

    if data_path.resolve() == out_path.resolve():
        parser.error("--out must differ from the input manifest")

    samples: list[dict] = []
    with open(data_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    if not samples:
        parser.error("Empty evaluation manifest")
    print(f"Loaded {len(samples)} samples from {data_path.name}")
    print(f"Backend        : {args.backend}")
    if args.backend == "nemo":
        print(f"NeMo cache dir : {args.nemo_cache_dir}")
    print(f"Mode           : {'text-only' if args.text_only else 'audio-guided'}")

    normalizer = NumberNormalizer(
        model_name=args.model,
        lazy_load=True,
        candidate_backend=args.backend,
        nemo_cache_dir=args.nemo_cache_dir,
    )

    results: list[dict] = []
    per_class: dict[str, list[dict]] = defaultdict(list)

    out_fh = open(out_path, "w")
    print(f"Writing per-sample details to {out_path}\n")

    for i, sample in enumerate(samples):
        sentence: str = sample["sentence"]
        ground_truth: str = sample["ground_truth"]
        cls: str = sample["class"]
        lang = sample.get("lang", "en")

        prediction = sentence  # fallback: no-op
        error_msg: str | None = None
        decisions = []
        started = perf_counter()
        try:
            audio, sr = (None, 16000) if args.text_only else load_audio(audio_root / sample["audio_filepath"])
            result = normalizer.normalize(audio, sentence, lang, sr)
            prediction = result.normalized_text
            decisions = result.decisions
        except Exception as exc:
            error_msg = str(exc)

        elapsed = perf_counter() - started
        exact = error_msg is None and normalise(prediction) == normalise(ground_truth)
        word_err = wer(ground_truth, prediction)

        record = {
            "idx": i,
            "lang": lang,
            "audio_filepath": sample.get("audio_filepath"),
            "mode": "text_only" if args.text_only else "audio",
            "backend": args.backend,
            "model": None if args.text_only else args.model,
            "seconds": elapsed,
            "audio_used": any(d.status == "scored" for d in decisions),
            "fallback": any(d.status in {"scoring_failed", "unmapped_language"} for d in decisions),
            "class": cls,
            "sentence": sentence,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "exact_match": exact,
            "wer": word_err,
            "error": error_msg,
        }
        results.append(record)
        per_class[cls].append(record)

        # Build per-span candidate detail, sorted best→worst by CTC score.
        spans_detail = []
        for decision in decisions:
            scores, chosen = decision.scores, decision.chosen
            sorted_candidates = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            spans_detail.append(
                {
                    "token": decision.span.text,
                    "start": decision.span.start,
                    "end": decision.span.end,
                    "status": decision.status,
                    "chosen": chosen,
                    "candidates": [
                        {
                            "text": cand,
                            "score": round(score, 6) if decision.status == "scored" and math.isfinite(score) else None,
                            "is_chosen": cand == chosen,
                        }
                        for cand, score in sorted_candidates
                    ],
                }
            )

        detail_record = {**record, "spans": spans_detail}
        out_fh.write(json.dumps(detail_record, ensure_ascii=False) + "\n")
        out_fh.flush()

        tick = "PASS" if exact else "FAIL"
        print(f"[{i:02d}] {tick}  ({cls})")
        print(f"      Input : {sentence}")
        print(f"      Pred  : {prediction}")
        print(f"      Truth : {ground_truth}")
        if not exact:
            print(f"      WER   : {word_err:.3f}")
        if error_msg:
            print(f"      ERROR : {error_msg}")
        print()

    out_fh.close()

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    n = len(results)
    n_correct = sum(r["exact_match"] for r in results)
    overall_acc = n_correct / n if n else 0.0
    overall_wer = sum(r["wer"] for r in results) / n if n else 0.0

    sep = "=" * 60
    print(sep)
    print("RESULTS SUMMARY")
    print(sep)
    print(f"  Samples         : {n}")
    print(f"  Exact-match acc : {n_correct}/{n} = {overall_acc:.1%}")
    print(f"  Used audio      : {sum(r['audio_used'] for r in results)}/{n}")
    print(f"  Fallback rows   : {sum(r['fallback'] for r in results)}")
    print(f"  Error rows      : {sum(r['error'] is not None for r in results)}")
    print(f"  Seconds per row : {sum(r['seconds'] for r in results) / n:.3f}")
    print(f"  Avg WER         : {overall_wer:.3f}")
    print()
    print("  Per-class breakdown:")
    col_w = max(len(c) for c in per_class) if per_class else 8
    for cls in sorted(per_class):
        cls_results = per_class[cls]
        m = len(cls_results)
        c = sum(r["exact_match"] for r in cls_results)
        a = c / m
        w = sum(r["wer"] for r in cls_results) / m
        print(f"    {cls:<{col_w}}  {c}/{m}  acc={a:.1%}  avg_wer={w:.3f}")
    print()


if __name__ == "__main__":
    main()
