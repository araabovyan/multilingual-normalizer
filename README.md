# Multilingual Normalizer

Make the numbers in a speech transcript match what the speaker said.

**How did the narrator read “750 feet”?** [▶ Listen to the 19-second recording](https://cdn.jsdelivr.net/gh/araabovyan/multilingual-normalizer@68d8c0cccee177141a7a77b13092d77fa4571b26/demo/audio/5105_28241_000021_000003.wav)

| Text only | Guided by the recording |
| --- | --- |
| seven hundred **and** fifty feet | seven hundred fifty feet |

Read by elongman, from *Off on a Comet!* Unmodified LibriTTS recording, Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Recording credits](https://github.com/araabovyan/multilingual-normalizer/blob/main/demo/audio/README.md)

For TTS and ASR dataset preparation, the normalizer generates possible readings, scores them against the recording, and inserts the selected words at the original character offsets.

Audio-guided selection matched 66/76 LibriTTS test-clean references, 46/46 on a separate LibriTTS dev-clean check, and 95/100 on LJ Speech. The strongest standalone NeMo result on each set was 64/76, 43/46 and 93/100 respectively. LibriTTS test-clean and LJ Speech informed the fixes. [Protocol and per-recording results](https://github.com/araabovyan/multilingual-normalizer/blob/main/docs/benchmarks/public-audio.md)

## Try it with text

Install v0.1.0 from PyPI with Python 3.10 or newer. To try the source checkout before publication, use `python -m pip install .`.

```sh
python -m pip install multilingual-normalizer==0.1.0
normalize-numbers --backend num2words --text 'There are 42 items.' --lang en
# There are forty-two items.
```

The base install uses NumPy and num2words. Text-only mode picks the first candidate. It works offline after installation.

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
    print(decision.span.span, decision.chosen, decision.status)
```

Use mono audio for the Python API. The CLI mixes stereo to mono. The ordered `decisions` list distinguishes repeated occurrences of the same token. A `scored` decision used a finite acoustic score. Other statuses are `text_only`, `single_candidate`, `unmapped_language`, and `scoring_failed`. These use the first candidate. `result.audio_used` is true if at least one decision was scored. The older `chosen_forms` and `all_scores` dictionaries expose the last occurrence of each token.

## Backends and demo

- Install `.[nemo]` for optional NeMo WFST candidates, or `.[audio,nemo]` to combine them with acoustic selection. The default backend tries NeMo first and falls back to num2words. Use `--backend num2words` for the lightweight path.
- Install `.[demo]` and run `python demo/app.py --backend num2words` from the checkout for the Gradio interface. Open `http://localhost:7860`. Add the `nemo` extra to try WFST candidates there.
- The detector handles cardinals, ordinals, years, English decades and month names with days, numeric dates, currency, percentages, decimals, phone numbers, times, fractions, versions, and English number labels and serials such as `No. 42-B` or `serial number X004`. Two-part slash expressions such as `3/15` are treated as fractions. Use a full date such as `3/15/2024` for a calendar reading.

See the [language matrix](https://github.com/araabovyan/multilingual-normalizer/blob/main/docs/LANGUAGES.md), [benchmark protocol and results](https://github.com/araabovyan/multilingual-normalizer/blob/main/docs/BENCHMARK.md), [contributor guide](https://github.com/araabovyan/multilingual-normalizer/blob/main/CONTRIBUTING.md), and [roadmap](https://github.com/araabovyan/multilingual-normalizer/blob/main/docs/ROADMAP.md). The project code is distributed under the [MIT license](https://github.com/araabovyan/multilingual-normalizer/blob/main/LICENSE).
