# Roadmap and release checklist

| Stage | Deliverable | Exit check |
| --- | --- | --- |
| 1. Repository readiness | Lightweight install, occurrence-aware decisions, scoring failure reporting, CI and examples | Review the branch and see the build and tests pass on GitHub |
| 2. Evidence | Expand the English development benchmark into a held-out set of 300–600 human-verified recordings across English, Spanish and Russian | Document provenance and redistribution rights, split by speaker, compare rule-only, deterministic NeMo, NeMo audio-assisted and CTC-guided methods |
| 3. Release | Package and test installation for the supported platforms and extras | Test a clean wheel and source install, check model and data terms, prepare release notes, configure trusted publishing and approve the release |
| 4. Public demo | Host the Gradio UI with licensed examples of ambiguous readings | Check playback, cold start, memory and fallback display on the deployment hardware |
| 5. Outreach | Publish measured examples and integration recipes | Link the release, dataset and live demo in the README before posting |

## Maintainer checklist for launch

- Set the repository description to “Audio-guided number normalization for speech datasets.” Suggested topics include `text-normalization`, `speech-processing`, `asr`, `tts`, and `ctc`.
- Enable private vulnerability reporting, configure required CI checks on the default branch, and label a first contribution that includes a written example and acceptance test.
- Approve the release, hosting destination, and dataset and model terms before sharing the demo or recordings.

## Launch-post draft

How did the speaker read “1200”? Multilingual Normalizer generates possible readings and scores them against a recording so speech dataset builders can match a transcript to the words spoken. Try the 750-foot elevation recording in the demo and compare the scores for “seven hundred fifty” and “seven hundred and fifty.” We'd welcome labeled examples where a candidate is missing or the model selects the wrong one. Include the language, written number and words you hear.

Add the verified release, benchmark and demo links when available.
