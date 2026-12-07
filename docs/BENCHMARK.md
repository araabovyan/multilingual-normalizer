# Evaluating spoken number choices

For the public-corpus comparison, demo recordings and standalone NeMo baselines, see [the public audio benchmark](benchmarks/public-audio.md).

The following historical development check uses recordings with unverified provenance. Use the licensed demo clips when sharing examples. The checkout includes two English development manifests. Some rows use the same written sentence with different recordings. For example, the first two stadium-capacity recordings say “twelve hundred” and “one thousand two hundred.” Audio-guided selection with num2words candidates matched both references.

## Repeat the comparison

Run these Bash commands from the repository root. The lockfile supplies the package versions. The audio extra downloads the MMS weights on first use unless they are already cached. NeMo uses the English grammar files in `nemo_cache/`.

```bash
uv sync --locked --extra audio --extra nemo
mkdir -p benchmark-output
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
for manifest in samples_with_audio samples_1_with_audio; do
  for backend in num2words nemo; do
    for mode in text audio; do
      options=()
      if [[ $mode == text ]]; then options+=(--text-only); fi
      .venv/bin/python scripts/eval_on_samples.py \
        --data "data/$manifest.jsonl" --backend "$backend" "${options[@]}" \
        --out "benchmark-output/$manifest-$backend-$mode.jsonl"
    done
  done
done
```

To pin the acoustic weights, pass `--model /path/to/models--facebook--mms-1b-all/snapshots/REVISION` to the evaluator. The snapshot must include the model, processor, vocabulary and language adapter. For a text-only baseline, a base install suffices when using num2words.

A manifest row contains `sentence`, `ground_truth`, `class`, `audio_filepath`, and optionally `lang` (default English). Relative audio paths resolve against `--audio-dir`, which defaults to the repository root. The evaluator reports full-sentence exact match after lowercasing and collapsing whitespace, and the mean of per-sentence word error rates. Punctuation and hyphens count. Elapsed time includes first-use initialization. Each JSONL result records the prediction, reference, span offsets, candidates, selection status and acoustic scores. Unscored values are JSON null. Check the error count and fallback count before comparing accuracy.

## Historical English development results

| Candidates | Selection | 25-row manifest | 44-row manifest | Combined exact match | Mean WER | Mean seconds/row |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| num2words rules | First candidate | 7/25 | 22/44 | 29/69 (42.0%) | 0.184 | <0.001 |
| num2words rules | MMS CTC | 23/25 | 33/44 | 56/69 (81.2%) | 0.055 | 0.94 |
| NeMo + num2words | First candidate | 8/25 | 21/44 | 29/69 (42.0%) | 0.213 | 0.46 |
| NeMo + num2words | MMS CTC | 23/25 | 37/44 | 60/69 (87.0%) | 0.040 | 1.45 |

These figures were recorded before the public-corpus scoring changes. Current code and public results are compared in the [public benchmark](benchmarks/public-audio.md). The 25-row manifest is `samples_with_audio.jsonl`. The 44-row manifest is `samples_1_with_audio.jsonl`. All 276 evaluations completed with zero processing errors and zero acoustic fallbacks. The num2words audio run used acoustic scores on 65 recordings. The combined backend used them on 67. The other recordings had a single candidate per span. The NeMo rows use this project's merged candidate list with up to 30 tagged options. The public benchmark includes standalone deterministic and audio-assisted NeMo.

Measured on Linux with an Intel Core i7-10700 CPU, four OpenMP threads, Python 3.10.12, torch 2.5.1+cu121 (CPU inference), transformers 5.3.0, num2words 0.5.14 and nemo-text-processing 1.1.0. Each manifest and mode ran in a separate process, with cached English grammars and MMS snapshot `3d33597edbdaaba14a8e858e2c8caa76e3cec0cd`. Timings include first-row setup and vary with cache, hardware and system load.

## Interpreting the misses

Of the nine combined-backend audio misses, four differed only in compound-number hyphenation and one differed only in “pm” spacing. Other misses changed the reading itself, including “seven seventy-two” for a flight number labeled “seven seven two.” Keep both kinds of misses visible when comparing scores. A future spoken-equivalence metric can supplement exact match once its rules are specified.

These manifests provide a development check on the existing English samples. A release benchmark still needs recording provenance and redistribution rights, independent reference review, held-out speakers, and Spanish and Russian coverage.
