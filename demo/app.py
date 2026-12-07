"""
Gradio demo — Multilingual Number Normalizer
============================================

Run:
    uv run python demo/app.py
    uv run python demo/app.py --backend nemo
    uv run python demo/app.py --backend nemo --nemo-cache-dir ./nemo_cache

Options:
    --backend          Candidate backend: 'nemo' (default) or 'num2words'
    --nemo-cache-dir   Directory for NeMo compiled grammar cache.
                       Default: ./nemo_cache (pre-compiled cache in the repo root)
                       Re-using the cache avoids ~8 min grammar compilation.

Opens at http://localhost:7860
"""

from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path

# Make sure the package is importable when run from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import gradio as gr

from normalizer import NumberNormalizer

# ---------------------------------------------------------------------------
# Globals set by parse_args() before the UI is built
# ---------------------------------------------------------------------------
_normalizer: NumberNormalizer
_backend: str
_nemo_cache_dir: str

# ---------------------------------------------------------------------------
# Language menu
# ---------------------------------------------------------------------------
LANGUAGES: dict[str, str] = {
    "English": "en",
    "Spanish": "es",
    "Russian": "ru",
}


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run(audio_input, text: str, language: str):
    lang = LANGUAGES.get(language, "en")

    # ── Normalization ─────────────────────────────────────────────────
    audio_np: np.ndarray | None = None
    sr = 16000

    if audio_input is not None:
        sr, raw = audio_input
        audio_np = raw.astype(np.float32)
        if audio_np.ndim > 1:
            audio_np = audio_np.mean(axis=1)
        # Gradio may deliver int16 PCM
        if audio_np.max() > 1.5:
            audio_np /= 32768.0

    result = _normalizer.normalize(audio_np, text, lang=lang, sample_rate=sr)

    preview = []
    # ── Score display ─────────────────────────────────────────────────
    scores_md = ""
    for decision in result.decisions:
        original, chosen, candidate_scores = decision.span.text, decision.chosen, decision.scores
        first_five = ", ".join(f"`{c}`" for c in list(candidate_scores)[:5])
        preview.append(f"**`{original}`** ({decision.span.number_type.value}) → {first_five}")
        scores_md += f"### `{original}` → **`{chosen}`**\n"
        if decision.status == "scored":
            sorted_items = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
            lines = []
            for i, (cand, score) in enumerate(sorted_items):
                marker = "✓" if i == 0 else " "
                if score > float("-inf"):
                    lines.append(f"`{marker}` `{score:+.3f}` → {cand}")
                else:
                    lines.append(f"`  ` `   -inf ` → {cand}")
            scores_md += "\n".join(lines) + "\n\n"
        else:
            scores_md += f"_Used first candidate ({decision.status.replace('_', ' ')})._\n\n"

    if not scores_md:
        scores_md = "_No numbers to normalize._"

    detection_md = "\n\n".join(preview) or "_No numbers detected in the input text._"
    return result.normalized_text, detection_md, scores_md


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

_AUDIO_DIR = Path(__file__).resolve().parent / "audio"
_TEXT_EXAMPLES = [
    [None, 'the surcharge will be $31',                        "English"],
    [None, 'call us at 555-123-4567',                          "English"],
    [None, 'he was born in 1984',                              "English"],
    [None, 'pi is approximately 3.14',                         "English"],
    [None, 'the discount is 15%',                              "English"],
    [None, 'the meeting is on 3/15/2024',                      "English"],
    [None, 'el precio es €25',                              "Spanish"],
    [None, 'родился в 1984 году',                              "Russian"],
]


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Multilingual Number Normalizer") as demo:

        gr.Markdown("""
# Multilingual Speech Number Normalizer

Convert **written numbers** in text to their **spoken form**, optionally guided by audio.

| Mode | How |
|------|-----|
| **Audio-guided** | Upload audio → CTC scoring with [MMS](https://huggingface.co/facebook/mms-1b-all) ranks the candidate readings |
| **Text-only** | Leave audio empty → first candidate is used (no model needed) |
        """)

        with gr.Row():
            with gr.Column(scale=1):
                audio_in = gr.Audio(
                    label="Audio (optional — enables audio-guided selection)",
                    type="numpy",
                    buttons=["download"],
                )
                text_in = gr.Textbox(
                    label="Input Text",
                    placeholder='e.g.  "the surcharge will be $31"',
                    lines=3,
                )
                lang_in = gr.Dropdown(
                    choices=list(LANGUAGES.keys()),
                    value="English",
                    label="Language",
                )
                run_btn = gr.Button("Normalize", variant="primary")

            with gr.Column(scale=1):
                out_text = gr.Textbox(
                    label="Normalized Text",
                    lines=3,
                    interactive=False,
                )
                out_detect = gr.Markdown(label="Detected numbers & candidates")
                out_scores = gr.Markdown(label="CTC Scores")

        recordings = json.loads((_AUDIO_DIR / "examples.json").read_text(encoding="utf-8"))
        audio_examples = [
            [str(_AUDIO_DIR / row["file"]), row["text"], row["language"]]
            for row in recordings
        ]
        gr.Examples(
            examples=audio_examples + _TEXT_EXAMPLES,
            example_labels=[
                *[f"Recording · {row['label']}" for row in recordings],
                *[f"Text · {row[1]}" for row in _TEXT_EXAMPLES],
            ],
            inputs=[audio_in, text_in, lang_in],
            label="Choose a recording or a text example",
        )

        gr.Markdown(
            "The 750 feet recording (elongman) and the 2.5 acres and 1858 recordings (Michele Fry) come from "
            "[LibriTTS](https://www.openslr.org/60/), Google LLC, "
            "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
            "The 12:30 recording is read by Linda Johnson for "
            "[LJ Speech](https://keithito.com/LJ-Speech-Dataset/), public domain in the US. "
            "All four clips are unmodified."
        )

        run_btn.click(
            fn=run,
            inputs=[audio_in, text_in, lang_in],
            outputs=[out_text, out_detect, out_scores],
        )

    return demo


if __name__ == "__main__":
    _DEFAULT_NEMO_CACHE = str(
        Path(__file__).resolve().parent.parent / "nemo_cache"
    )

    parser = argparse.ArgumentParser(
        description="Multilingual Number Normalizer — Gradio demo"
    )
    parser.add_argument(
        "--backend",
        choices=["num2words", "nemo"],
        default="nemo",
        help="Candidate generation backend (default: nemo)",
    )
    parser.add_argument(
        "--nemo-cache-dir",
        default=_DEFAULT_NEMO_CACHE,
        metavar="DIR",
        help=(
            "Directory for NeMo compiled grammar cache "
            f"(default: {_DEFAULT_NEMO_CACHE}). "
            "Re-using the cache avoids ~8 min grammar compilation on first run."
        ),
    )
    parser.add_argument(
        "--port", type=int, default=7860, help="Server port (default: 7860)"
    )
    args = parser.parse_args()

    _backend = args.backend
    _nemo_cache_dir = args.nemo_cache_dir
    _normalizer = NumberNormalizer(
        candidate_backend=_backend,
        nemo_cache_dir=_nemo_cache_dir,
    )

    print(f"Backend        : {_backend}")
    if _backend == "nemo":
        print(f"NeMo cache dir : {_nemo_cache_dir}")

    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=False, theme=gr.themes.Soft())
