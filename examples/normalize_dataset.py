"""Normalize one transcript per JSONL row using its accompanying recording."""

import argparse
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import soundfile as sf
from normalizer import NumberNormalizer


def normalize_row(row, directory, normalizer):
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    for key in ("audio", "text"):
        if not isinstance(row.get(key), str):
            raise ValueError(f"expected a string for {key!r}")
    lang = row.get("lang", "en")
    if not isinstance(lang, str) or not lang.strip():
        raise ValueError("expected a language code for 'lang'")

    samples, rate = sf.read(directory / row["audio"], dtype="float32", always_2d=True)
    if not len(samples):
        raise ValueError("empty recording")
    result = normalizer.normalize(samples.mean(axis=1), row["text"], lang, rate)
    output = dict(row, normalized_text=result.normalized_text, audio_used=result.audio_used)
    return output, len(samples) / rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="input JSONL with audio, text and optional lang")
    parser.add_argument("output", type=Path, help="destination JSONL")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--model", default="facebook/mms-1b-all", help="model ID or local directory")
    args = parser.parse_args()
    if args.manifest.resolve() == args.output.resolve():
        parser.error("choose a different file for the output")

    start = time.perf_counter()
    normalizer = NumberNormalizer(candidate_backend="num2words", device=args.device, model_name=args.model)
    count = scored = 0
    audio_seconds = 0.0
    temporary = None
    try:
        with args.manifest.open(encoding="utf-8") as source, NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=args.output.parent, delete=False
        ) as dest:
            temporary = Path(dest.name)
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row, duration = normalize_row(json.loads(line), args.manifest.parent, normalizer)
                except (OSError, RuntimeError, ValueError) as error:
                    parser.exit(1, f"{args.manifest}:{line_number}: {error}\n")
                dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
                scored += row["audio_used"]
                audio_seconds += duration
        temporary.replace(args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    elapsed = time.perf_counter() - start
    print(f"{count} rows | {audio_seconds:.2f} s of audio | {elapsed:.2f} s elapsed | "
          f"audio used in {scored}/{count} rows")


if __name__ == "__main__":
    main()
