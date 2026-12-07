# Number readings in public English speech corpora

Each method starts with the same written transcript. The two audio-guided methods also receive the corresponding English audiobook recording. The results measure agreement with the published normalized transcript. The project implementation was evaluated at commit `4daf7cd`.

## Results

Each cell gives the number and percentage of complete utterances matching the published normalized words.

| Method | LibriTTS test-clean, 76 clips | LJ Speech 1.1, 100 clips |
| --- | ---: | ---: |
| num2words rules | 53 (69.7%) | 91 (91%) |
| NeMo deterministic | **64 (84.2%)** | 63 (63%) |
| NeMo ASR + CER | 60 (78.9%) | 93 (93%) |
| Project, text only | 53 (69.7%) | 91 (91%) |
| Project, audio-guided | 53 (69.7%) | **96 (96%)** |

On LibriTTS, audio corrected one project reading and introduced one mismatch. The 750-foot elevation gained a match when audio selected “seven hundred fifty.” The year 1858 lost a match when audio selected “one thousand eight hundred fifty-eight.” Both clips are in the [demo recordings](../../demo/audio/README.md).

On LJ Speech, audio corrected five project readings and retained all 91 text-only matches. Examples include reading the post office box number 2915 digit by digit and £1400 as “fourteen hundred pounds.” Two of the five improvements concern the same amount, $13.87, in different utterances by the same reader.

Calendar dates help explain the difference between corpora. Among clips containing a spelled-out month followed by a one- or two-digit day, the project matched 0 of 9 LibriTTS utterances and all 22 LJ Speech utterances. Deterministic NeMo matched 8 of 9 and 0 of 22, respectively. For example, LibriTTS gives “August fifteenth” for August 15, while LJ Speech gives “April twenty-four” for April 24. These are whole-utterance scores on a subset inspected after the run. The corpus references and single LJ Speech reader limit conclusions about other speakers and languages.

The project acoustically scored at least one number in 63 of 76 LibriTTS clips and 76 of 100 LJ Speech clips. The remaining clips had only single-candidate spans or no detected span. All 176 clips count toward every method's denominator. The [per-recording results](public-audio-results.csv) give the dataset IDs, match flags (1 for an exact match) and counts of detected and scored spans.

## Corpora and selection

- **LibriTTS test-clean** supplies multi-speaker recordings and parallel original and normalized text. Google generated the normalized text with its TTS text normalizer and aligned it to the audio. It is a useful reference with a known preference for those text rules. The corpus is licensed under CC BY 4.0. [OpenSLR 60](https://www.openslr.org/60/)
- **LJ Speech 1.1** supplies recordings of Linda Johnson reading seven works, with transcriptions and normalized transcriptions. Keith Ito reports manual alignment and a QA pass. The publisher identifies the text, audio and annotations as public domain in the US. [LJ Speech dataset](https://keithito.com/LJ-Speech-Dataset/)
- **NVIDIA Numb3rs** is another relevant benchmark with human-verified synthetic audio, written/spoken pairs and twelve categories including money, telephone and time. Its CC BY-NC-SA 4.0 terms differ from the two corpora used here. The results and demo below use LibriTTS and LJ Speech. [Numb3rs dataset card](https://huggingface.co/datasets/nvidia/Numb3rs)

Include every row with an ASCII digit in the original transcript and a nonempty, digit-free reference. Rank eligible IDs by the SHA-256 digest of the UTF-8 ID and take the first 100 per corpus. This selects all **76** eligible clips from 4,837 LibriTTS test-clean utterances (14 readers) and **100 of 1,489** eligible clips from 13,100 LJ Speech utterances (one reader). Selection uses neither system predictions nor detector success. Each method receives the same written text, and audio methods receive the same recording.

## Systems and scoring

1. **num2words rules** uses the project's detector, rule-based candidates and first reading.
2. **NeMo deterministic** uses NVIDIA's standalone English `Normalizer` on the full written transcript.
3. **NeMo ASR + CER** uses NVIDIA's standalone `NormalizerWithAudio.normalize`, with the greedy English MMS transcription as its audio evidence and up to 30 tagged options. It chooses by character error rate. The reference transcript is used only for evaluation. [NeMo audio-based normalizer](https://github.com/NVIDIA/NeMo-text-processing/blob/main/nemo_text_processing/text_normalization/normalize_with_audio.py)
4. **Project, text only** takes the first merged NeMo/num2words candidate for each detected number.
5. **Project, audio-guided** uses the same candidates and scores full-sentence variants directly against the recording with English MMS CTC.

The primary metric is the number of complete utterances with exactly the same word sequence as the reference. Comparison case-folds, removes apostrophes and treats other punctuation, including hyphens, as word boundaries. Digits remain distinct from number words. Extra words, alternate readings and unrelated abbreviation expansions can all change the score. Each recording counts once, including recordings with several numbers.

## Additional language coverage

Spanish and Russian have no scores in this comparison. Google FLEURS has recordings and raw and normalized transcripts for both languages under CC BY 4.0. A speaker-level number-reading evaluation would need reviewers to check the exact words used for each numeral. The default MMS model card also lists FLEURS as training data, so split provenance matters for any follow-up comparison. [FLEURS](https://huggingface.co/datasets/google/fleurs) · [MMS model card](https://huggingface.co/facebook/mms-1b-all)

## Reproduce

Download the [LibriTTS test-clean archive](https://openslr.elda.org/resources/60/test-clean.tar.gz) and [LJ Speech 1.1 archive](https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2) and extract them into a corpus directory. The SHA-256 hashes of the archives used here are `234ea5b25859102a87024a4b9b86641f5b5aaaf1197335c95090cde04fe9a4f5` and `be1a30453f28eb8dd26af4101ae40cbf2c50413b1bb21936cbcdc6fae3de8aa5`, respectively.

Run from the repository root. Set `CORPORA` to the directory containing the two extracted folders and `MMS` to the cached `facebook/mms-1b-all` snapshot directory (revision `3d33597edbdaaba14a8e858e2c8caa76e3cec0cd`, including the English adapter). The model card lists its own [CC BY-NC 4.0 terms](https://huggingface.co/facebook/mms-1b-all).

```bash
uv sync --locked --extra audio --extra nemo
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/compare_public_audio.py libritts "$CORPORA/LibriTTS" \
  benchmark-output/libritts-public.jsonl --model "$MMS"
.venv/bin/python scripts/compare_public_audio.py ljspeech "$CORPORA/LJSpeech-1.1" \
  benchmark-output/ljspeech-public.jsonl --model "$MMS"
```

This run used Python 3.10.12, PyTorch 2.5.1, Transformers 5.3.0, nemo-text-processing 1.1.0 and num2words 0.5.14. The driver uses the repository's English grammar cache, resamples to 16 kHz and runs on CPU. Its JSONL records the original clip ID, audio path, reference, all five predictions, individual matches, greedy ASR transcript and the project's acoustic selection status.
