# Multilingual Normalizer

Make the numbers in a speech transcript match the recording. A speaker can read `1200` as “twelve hundred” or “one thousand two hundred.” For TTS and ASR dataset preparation, the normalizer generates possible readings, scores each in the context of the sentence with a CTC acoustic model, and inserts the selected words at the original character offsets.

On two public English audiobook datasets, audio-guided selection matched 53 of 76 LibriTTS references and 96 of 100 LJ Speech references. Text-only selection matched 53 and 91 respectively. Standalone deterministic NeMo led on LibriTTS (64 of 76) and the audio-guided project led on the LJ Speech sample. [Five-method comparison and per-recording results](docs/benchmarks/public-audio.md)

## Try it with text

From this checkout, using Python 3.10 or newer in a virtual environment:

```sh
python -m pip install .
normalize-numbers --backend num2words --text 'There are 42 items.' --lang en
# There are forty-two items.
```

The base install uses NumPy and num2words. Text-only mode picks the first candidate. It works offline after installation.

## Try it with a recording

```sh
python -m pip install '.[audio]'
normalize-numbers --backend num2words --audio demo/audio/8463_294825_000042_000000.wav \
  --text 'HECTARE Roughly 2.5 acres' --lang en --verbose
```

This example is read by Michele Fry. The demo also includes a clock time and a three-digit number with two common readings. [Recording sources and terms](demo/audio/README.md)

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

See the [language matrix](docs/LANGUAGES.md), [benchmark protocol and results](docs/BENCHMARK.md), [contributor guide](CONTRIBUTING.md), and [roadmap](docs/ROADMAP.md). The project code is distributed under the [MIT license](LICENSE).
