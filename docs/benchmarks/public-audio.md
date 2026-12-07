# Number readings in public English speech corpora

Each method starts with the same written transcript. The two audio-guided methods also receive the corresponding English audiobook recording. The results measure agreement with the published normalized transcript. The revised implementation is commit `18f3d99`. The previous implementation is from `90e8b73`. LibriTTS test-clean and LJ Speech informed development. LibriTTS dev-clean was reserved for a separate validation run.

## Results

Each cell counts complete utterances matching the published normalized words. All systems used the same clip IDs, transcripts and scoring rule.

| Method | LibriTTS test-clean (76) | LibriTTS dev-clean (46) | LJ Speech (100) |
| --- | ---: | ---: | ---: |
| Project, audio-guided before fixes | 53 | 44 | 96 |
| num2words rules | 56 | 39 | 93 |
| NeMo deterministic | 64 | 39 | 63 |
| NeMo ASR + CER | 60 | 43 | 93 |
| Project, text only | 56 | 39 | 93 |
| **Project, audio-guided after fixes** | **66** | **46** | **95** |

On LibriTTS test-clean, the revised audio-guided system corrected 13 mismatches and retained all 53 previous matches. For the nine utterances with a spelled-out month followed by a numeric day, it went from 0 to 9 matches. The detector now offers both readings of a day, expands abbreviated months, recognizes English decades and keeps grouped denominators intact in fractions such as `1/28,000`.

Ten test-clean utterances still differ. Three retain the written equals sign, two include an extra “and” inside a number, and the other five involve “oh” versus “o”, abbreviations, an ampersand or word boundaries.

The 1858 demo isolates a separate scoring error. In the uppercase context before the year, the former English tokenizer input produced 19 unknown tokens out of 23. Dividing CTC loss by candidate length also favored longer readings. On this recording, holding the encoder output and candidates fixed, either cleaning the acoustic target or switching to a common per-frame denominator recovered “eighteen fifty-eight.” The revised scorer uses both changes. [Demo recordings](../../demo/audio/README.md)

On LibriTTS dev-clean, the old system matched 44 and the revised system matched 46 of 46. The two recovered dates were “June ninth” and “July twenty-fifth.” This split was scored separately after implementing the fixes. None of its 13 readers occur among the 14 readers in the test-clean selection. Both LibriTTS splits use automatically normalized reference text.

On LJ Speech the revised system gained 3 matches and lost 4 against the old system. On clip `LJ045-0150`, for example, it selects “November eighteenth,” also present in the greedy acoustic transcript, while the corpus gives “November eighteen.” That counts as a miss under the original metric. The three new matches cover two numbered labels and a serial ID. All four lost matches are calendar dates. The LJ Speech references come from a single reader.

The [per-recording results](public-audio-results.csv) include clip IDs, match flags for all five methods, the previous project's audio-guided match flag, and counts of detected and acoustically scored spans. All 222 recordings count toward the results. The standalone NeMo outputs for the two original sets were retained from the original benchmark. We ran both standalone NeMo baselines on dev-clean and reran the project on every recording.

## Corpora and selection

- **LibriTTS test-clean** supplies multi-speaker recordings and parallel original and normalized text. Google generated the normalized text with its TTS text normalizer and aligned it to the audio. It is a useful reference with a known preference for those text rules. The corpus is licensed under CC BY 4.0. [OpenSLR 60](https://www.openslr.org/60/)
- **LJ Speech 1.1** supplies recordings of Linda Johnson reading seven works, with transcriptions and normalized transcriptions. Keith Ito reports manual alignment and a QA pass. The publisher identifies the text, audio and annotations as public domain in the US. [LJ Speech dataset](https://keithito.com/LJ-Speech-Dataset/)
- **NVIDIA Numb3rs** is another relevant benchmark with human-verified synthetic audio, written/spoken pairs and twelve categories including money, telephone and time. Its CC BY-NC-SA 4.0 terms differ from the two corpora used here. The results and demo use LibriTTS and LJ Speech. [Numb3rs dataset card](https://huggingface.co/datasets/nvidia/Numb3rs)

Include every row with an ASCII digit in the original transcript and a nonempty, digit-free reference. Rank eligible IDs by the SHA-256 digest of the UTF-8 ID and take the first 100 per corpus partition. This selects all **76** eligible clips from 4,837 LibriTTS test-clean utterances (14 readers) and all **46** eligible clips from 5,736 LibriTTS dev-clean utterances (13 readers, none shared with the test-clean selection). LJ Speech contributes **100 of 1,489** eligible clips from 13,100 LJ Speech utterances (one reader). Selection uses neither system predictions nor detector success. Each method receives the same written text, and audio methods receive the same recording.

## Systems and scoring

1. **num2words rules** uses the project's detector, rule-based candidates and first reading.
2. **NeMo deterministic** uses NVIDIA's standalone English `Normalizer` on the full written transcript.
3. **NeMo ASR + CER** uses NVIDIA's standalone `NormalizerWithAudio.normalize`, with the greedy English MMS transcription as its audio evidence and up to 30 tagged options. It chooses by character error rate. The reference transcript is used only for evaluation. [NeMo audio-based normalizer](https://github.com/NVIDIA/NeMo-text-processing/blob/main/nemo_text_processing/text_normalization/normalize_with_audio.py)
4. **Project, text only** takes the first merged NeMo/num2words candidate for each detected number.
5. **Project, audio-guided** uses the same candidates and scores full-sentence variants directly against the recording with English MMS CTC. It canonicalizes case and punctuation for the English acoustic target and divides the sequence log-likelihood by the recording’s frame count. All candidates for one recording share that denominator.

The primary metric is the number of complete utterances with exactly the same word sequence as the reference. Comparison case-folds, removes apostrophes and treats other punctuation, including hyphens, as word boundaries. Digits remain distinct from number words. Extra words, alternate readings and unrelated abbreviation expansions can all change the score. Each recording counts once, including recordings with several numbers.

## Additional language coverage

Spanish and Russian have no scores in this comparison. Google FLEURS has recordings and raw and normalized transcripts for both languages under CC BY 4.0. A speaker-level number-reading evaluation would need reviewers to check the exact words used for each numeral. The default MMS model card also lists FLEURS as training data, so split provenance matters for any follow-up comparison. [FLEURS](https://huggingface.co/datasets/google/fleurs) · [MMS model card](https://huggingface.co/facebook/mms-1b-all)

## Reproduce

Download the [LibriTTS test-clean archive](https://openslr.elda.org/resources/60/test-clean.tar.gz) and [LJ Speech 1.1 archive](https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2) and extract them into a corpus directory. The SHA-256 hashes of the archives used here are `234ea5b25859102a87024a4b9b86641f5b5aaaf1197335c95090cde04fe9a4f5` and `be1a30453f28eb8dd26af4101ae40cbf2c50413b1bb21936cbcdc6fae3de8aa5`, respectively.

For the validation run, extract the [LibriTTS dev-clean archive](https://openslr.elda.org/resources/60/dev-clean.tar.gz) into the same corpus directory. Its SHA-256 is `da0864e1bd26debed35da8a869dd5c04dfc27682921936de7cff9c8a254dbe1a`.

Run from the repository root. Set `CORPORA` to the directory containing the two extracted folders and `MMS` to the cached `facebook/mms-1b-all` snapshot directory (revision `3d33597edbdaaba14a8e858e2c8caa76e3cec0cd`, including the English adapter). The model card lists its own [CC BY-NC 4.0 terms](https://huggingface.co/facebook/mms-1b-all).

```bash
uv sync --locked --extra audio --extra nemo
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/compare_public_audio.py libritts "$CORPORA/LibriTTS" \
  benchmark-output/libritts-public.jsonl --model "$MMS"
.venv/bin/python scripts/compare_public_audio.py ljspeech "$CORPORA/LJSpeech-1.1" \
  benchmark-output/ljspeech-public.jsonl --model "$MMS"
.venv/bin/python scripts/compare_public_audio.py libritts "$CORPORA/LibriTTS" \
  benchmark-output/libritts-dev-public.jsonl --split dev-clean --model "$MMS"
```

This run used Python 3.10.12, PyTorch 2.5.1, Transformers 5.3.0, nemo-text-processing 1.1.0 and num2words 0.5.14. The driver uses the repository's English grammar cache, resamples to 16 kHz and runs on CPU. Its JSONL records the original clip ID, audio path, reference, all five predictions, individual matches, greedy ASR transcript and the project's acoustic selection status.
