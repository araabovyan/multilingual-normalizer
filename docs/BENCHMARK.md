# Evaluating spoken number choices

## Reproduce the published results

Use the [public benchmark instructions](benchmarks/public-audio.md#reproduce) to download LibriTTS test-clean, LibriTTS dev-clean and LJ Speech 1.1, verify their checksums, and run the five methods on the same 222 recordings. The [per-recording results](benchmarks/public-audio-results.csv) list the selected IDs and exact matches.

For a quick audio-guided example from the checkout, follow [Try it with a recording](../README.md#try-it-with-a-recording). The four included WAVs and their sources are listed in the [demo credits](../demo/audio/README.md).

## Evaluate your own manifest

Each JSONL row supplies `sentence`, `ground_truth`, `class` and `audio_filepath`. The optional `lang` field defaults to English. From the repository root, set `MANIFEST` to your JSONL file and `AUDIO_ROOT` to the directory its audio paths are relative to.

```bash
uv sync --locked --extra audio
mkdir -p benchmark-output
.venv/bin/python scripts/eval_on_samples.py --backend num2words \
  --data "$MANIFEST" --audio-dir "$AUDIO_ROOT" --out benchmark-output/custom.jsonl
```

Add `--text-only` to evaluate the first candidate without loading audio. This evaluator counts punctuation and hyphens when checking exact matches and reports mean per-sentence word error rate. The public benchmark uses the [published word-sequence metric](benchmarks/public-audio.md#systems-and-scoring).

The two manifests under `data/` are historical text fixtures. The 70 legacy WAVs were removed because their source could not be verified.
