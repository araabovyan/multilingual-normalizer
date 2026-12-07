"""
Print all candidates and their CTC scores for every entry in a .jsonl file.

Usage:
    python scripts/score_candidates.py [sample.jsonl] [--lang en]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from normalizer import NumberNormalizer, SpanDecision


def load_audio(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    return audio, sr


def print_scores(decision: SpanDecision, gold_fragment: str | None = None) -> None:
    col = 48
    span = decision.span
    print(f"  Span: {span.text!r} [{span.start}:{span.end}] ({span.number_type.value})")
    print(f"  {'Candidate':<{col}}  {'Score':>8}  Notes")
    print(f"  {'-' * col}  {'--------'}  -----")

    for cand, score in sorted(decision.scores.items(), key=lambda x: -x[1]):
        notes = []
        if cand == decision.chosen:
            notes.append("chosen")
        if gold_fragment and cand.lower().strip() == gold_fragment.lower().strip():
            notes.append("gold")
        score_str = f"{score:>8.3f}" if score > float("-inf") else "    -inf"
        if decision.status != "scored":
            score_str = "     n/a"
        print(f"  {cand:<{col}}  {score_str}  {', '.join(notes)}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Score candidates for each sample.")
    parser.add_argument("jsonl", nargs="?", default="sample.jsonl")
    parser.add_argument("--lang", default="en", help="Language code (default: en)")
    parser.add_argument("--no-audio", action="store_true", help="Skip audio scoring")
    args = parser.parse_args()

    jsonl_path = Path(args.jsonl)
    if not jsonl_path.exists():
        sys.exit(f"File not found: {jsonl_path}")

    entries = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    lang = args.lang
    normalizer = NumberNormalizer()

    for idx, entry in enumerate(entries, 1):
        text = entry["input"]
        gold = entry.get("gold", "")
        audio_path = entry.get("audio", "")

        print("=" * 70)
        print(f"Sample {idx}")
        print(f"  Input : {text}")
        print(f"  Gold  : {gold}")
        print(f"  Audio : {audio_path}")
        print()

        audio, sr = None, 16000
        if not args.no_audio and audio_path:
            try:
                audio, sr = load_audio(audio_path)
            except Exception as e:
                print(f"  [warn] Could not load audio: {e}")

        result = normalizer.normalize(audio, text, lang, sr)
        if not result.spans:
            print("  No number spans detected.\n")
            continue

        for decision in result.decisions:
            span = decision.span
            print(f"  Selection: {decision.status}")
            # Try to identify which gold token corresponds to this span
            gold_fragment = None
            if gold:
                # Rough heuristic: grab the gold tokens at the same character position
                pre_text = text[: span.start]
                word_idx = len(pre_text.split())
                gold_words = gold.split()
                n_words = len(span.text.split())
                if word_idx < len(gold_words):
                    gold_fragment = " ".join(gold_words[word_idx : word_idx + max(n_words, 3)])

            print_scores(decision, gold_fragment)

        print()


if __name__ == "__main__":
    main()
