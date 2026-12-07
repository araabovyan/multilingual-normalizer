# Multilingual Normalizer

Make the numbers in a speech transcript match what the speaker said.

**How did the narrator read “750 feet”?** Press play and turn on sound in the 19-second clip below.

https://github.com/user-attachments/assets/d0fd6185-2062-492f-937f-5c3f2bfc4c04

| Text only | Guided by the recording |
| --- | --- |
| seven hundred **and** fifty feet | seven hundred fifty feet |

Read by elongman, from *Off on a Comet!* The player pairs the full LibriTTS clip with a title card. Audio re-encoded from the original WAV, Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Recording credits and original WAV](https://github.com/araabovyan/multilingual-normalizer/blob/main/demo/audio/README.md)

For TTS and ASR dataset preparation, the normalizer generates possible readings, scores them against the recording, and inserts the selected words at the original character offsets.

Audio-guided selection matched 66/76 LibriTTS test-clean references, 46/46 on a separate LibriTTS dev-clean check, and 95/100 on LJ Speech. The strongest standalone NeMo result on each set was 64/76, 43/46 and 93/100 respectively. LibriTTS test-clean and LJ Speech informed the fixes. [Protocol and per-recording results](https://github.com/araabovyan/multilingual-normalizer/blob/main/docs/benchmarks/public-audio.md)

## Try it with text

Install v0.1.0 from PyPI with Python 3.10 or newer.

```sh
python -m pip install multilingual-normalizer==0.1.0
normalize-numbers --backend num2words --text 'There are 42 items.' --lang en
# There are forty-two items.
```

The base install uses NumPy and num2words. Text-only mode picks the first candidate. It works offline after installation.

## Try it on a dataset

Run the two-row example with the published package and the recordings in this repository. The first audio-scored row loads the model and English adapter, downloading them if needed.

```sh
git clone https://github.com/araabovyan/multilingual-normalizer.git
cd multilingual-normalizer
python -m pip install 'multilingual-normalizer[audio]==0.1.0'
python examples/normalize_dataset.py examples/mini.jsonl normalized.jsonl
```

| Input transcript | Normalized output | Audio used |
| --- | --- | --- |
| HECTARE Roughly 2.5 acres | HECTARE Roughly two point five acres | No · one candidate |
| ARRIVAL FROM MARYLAND, 1858. | ARRIVAL FROM MARYLAND, eighteen fifty-eight. | Yes · compared readings |

**Measured time:** 5.90 seconds from launch to exit for 6.10 seconds of audio on an Intel Core i7-10700 CPU with four inference threads. That includes loading cached MMS weights and the English adapter. The script reported 5.12 seconds inside the process. A first-time download adds to the runtime.

To try your own recordings, save one JSON object per line in `my-data.jsonl`. Use paths relative to that file or absolute paths. Each transcript should match one complete clip. The optional `lang` field defaults to `en`.

```json
{"audio":"clips/arrival.wav","text":"ARRIVAL FROM MARYLAND, 1858.","lang":"en"}
```

```sh
python examples/normalize_dataset.py my-data.jsonl normalized.jsonl
```

The output keeps your input fields and adds `normalized_text` and `audio_used`. A true value means at least one number in the row received an acoustic score. The script handles mono or multichannel WAVs and reuses the model across rows. Use `--device cuda` to run on a GPU.

## Try it with a recording

Run this example from the repository checkout, which includes the credited recordings.

```sh
python -m pip install '.[audio]'
normalize-numbers --backend num2words --audio demo/audio/8463_294825_000042_000000.wav \
  --text 'HECTARE Roughly 2.5 acres' --lang en --verbose
```

This example is read by Michele Fry. The demo also includes a clock time and a three-digit number with two common readings. [Recording sources and terms](https://github.com/araabovyan/multilingual-normalizer/blob/main/demo/audio/README.md)

The default model is [facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all). The first audio run needs the model weights and the language adapter, either downloaded or already cached. Inference runs on CPU or CUDA. Each ambiguous span is scored within the sentence while other spans use their default readings. All candidates for one recording share an encoder pass.

```python
import soundfile as sf
from normalizer import NumberNormalizer

audio, sr = sf.read("demo/audio/8463_294825_000042_000000.wav", dtype="float32")
nn = NumberNormalizer(candidate_backend="num2words")
result = nn.normalize(audio, "HECTARE Roughly 2.5 acres", "en", sr)
print(result.normalized_text)
for decision in result.decisions:
    print(decision.span.text, decision.chosen, decision.status)
```

Use mono audio for the Python API. The CLI mixes stereo to mono. The ordered `decisions` list distinguishes repeated occurrences of the same token. A `scored` decision used a finite acoustic score. Other statuses are `text_only`, `single_candidate`, `unmapped_language`, and `scoring_failed`. These use the first candidate. `result.audio_used` is true if at least one decision was scored. The older `chosen_forms` and `all_scores` dictionaries expose the last occurrence of each token.

## Backends and demo

- Install `.[nemo]` for optional NeMo WFST candidates, or `.[audio,nemo]` to combine them with acoustic selection. The default backend tries NeMo first and falls back to num2words. Use `--backend num2words` for the lightweight path.
- Install `.[demo]` and run `python demo/app.py --backend num2words` from the checkout for the Gradio interface. Open `http://localhost:7860`. Add the `nemo` extra to try WFST candidates there.
- The detector handles cardinals, ordinals, years, English decades and month names with days, numeric dates, currency, percentages, decimals, phone numbers, times, fractions, versions, and English number labels and serials such as `No. 42-B` or `serial number X004`. Two-part slash expressions such as `3/15` are treated as fractions. Use a full date such as `3/15/2024` for a calendar reading.

See the [language matrix](https://github.com/araabovyan/multilingual-normalizer/blob/main/docs/LANGUAGES.md), [benchmark protocol and results](https://github.com/araabovyan/multilingual-normalizer/blob/main/docs/BENCHMARK.md), [contributor guide](https://github.com/araabovyan/multilingual-normalizer/blob/main/CONTRIBUTING.md), and [roadmap](https://github.com/araabovyan/multilingual-normalizer/blob/main/docs/ROADMAP.md). The project code is distributed under the [MIT license](https://github.com/araabovyan/multilingual-normalizer/blob/main/LICENSE).
