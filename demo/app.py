"""
demo/app.py — Gradio Demo: PetEVAL Veterinary Syndromic Classification

Uses the fine-tuned PetBERT model to predict ICD-11 syndromic categories
from a free-text veterinary consultation note.

Run locally:
    python demo/app.py

Deploy to HuggingFace Spaces:
    1. Go to https://huggingface.co/spaces
    2. New Space → Gradio → name it "peteval-demo"
    3. Upload this file and requirements.txt
    4. Set HF_TOKEN as a Space secret
"""

import ast
import os
import pickle
import re

import gradio as gr
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ── CONFIG — change paths here if needed ──────────────────────────────────────
MODEL_DIR   = os.environ.get("MODEL_DIR", "../models/petbert_checkpoint")
MLB_PATH    = os.environ.get("MLB_PATH",  "../data/mlb.pkl")
MAX_LENGTH  = 512
THRESHOLD   = 0.5     # sigmoid probability above which a label is predicted
TOP_N_WORDS = 5       # number of influential words shown in the explanation

# Veterinary abbreviation dictionary — same as notebook 02
VET_ABBREVS = {
    "v+"    : "vomiting",
    "d+"    : "diarrhea",
    "NAD"   : "no abnormality detected",
    "BAR"   : "bright alert responsive",
    "ADR"   : "not acting normally",
    "BID"   : "twice daily",
    "TID"   : "three times daily",
    "SID"   : "once daily",
    "Dx"    : "diagnosis",
    "Hx"    : "history",
    "Tx"    : "treatment",
    "GE"    : "gastroenteritis",
    "ausc"  : "auscultation",
    "TPR"   : "temperature pulse respiration",
    "MM"    : "mucous membranes",
    "CRT"   : "capillary refill time",
    "SOB"   : "shortness of breath",
    "PU/PD" : "polyuria polydipsia",
    "W/L"   : "weight loss",
    "BCS"   : "body condition score",
}

# Pre-compile abbreviation pattern for speed
_abbrev_pattern = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in VET_ABBREVS) + r")\b"
)


# ── Load model and artefacts ──────────────────────────────────────────────────
def load_model():
    """Load the fine-tuned PetBERT model, tokenizer, and MultiLabelBinarizer."""
    if not os.path.isdir(MODEL_DIR) or not any(
        f.endswith((".json", ".bin", ".safetensors"))
        for f in os.listdir(MODEL_DIR) if os.path.isfile(os.path.join(MODEL_DIR, f))
    ):
        raise FileNotFoundError(
            f"Model checkpoint not found or empty: {MODEL_DIR}\n"
            "Download the petbert_checkpoint folder from Google Drive and place it in models/."
        )
    if not os.path.isfile(MLB_PATH):
        raise FileNotFoundError(
            f"MLB not found: {MLB_PATH}\n"
            "Run notebooks 01 and 02 to generate mlb.pkl in data/."
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()

    with open(MLB_PATH, "rb") as f:
        mlb = pickle.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    return tokenizer, model, mlb, device


# Load once at startup so inference is fast
try:
    tokenizer, model, mlb, device = load_model()
    MODEL_LOADED = True
    LABEL_CLASSES = list(mlb.classes_)
    print(f"Model loaded from {MODEL_DIR} on {device}")
    print(f"Labels ({len(LABEL_CLASSES)}): {LABEL_CLASSES}")
except FileNotFoundError as e:
    MODEL_LOADED = False
    LABEL_CLASSES = []
    print(f"WARNING: {e}")
    print("Running in DEMO MODE — predictions will be simulated.")


# ── Text preprocessing — mirrors notebook 02 ─────────────────────────────────
def preprocess(text: str) -> str:
    """Expand veterinary abbreviations, lowercase, and normalise whitespace."""
    text = _abbrev_pattern.sub(lambda m: VET_ABBREVS[m.group(0)], text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Inference ─────────────────────────────────────────────────────────────────
def predict(text: str):
    """
    Run inference on a raw veterinary consultation note.
    Returns predicted labels with confidence scores and a word importance table.
    """
    if not text or not text.strip():
        return "Please enter a consultation note.", "", ""

    # ── Step 1: Preprocess input ───────────────────────────────────────────────
    clean = preprocess(text)

    # ── Step 2: Run model ─────────────────────────────────────────────────────
    if MODEL_LOADED:
        inputs = tokenizer(
            clean,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            logits = model(**inputs).logits[0]  # shape: (n_labels,)

        probs = torch.sigmoid(logits).cpu().numpy()

    else:
        # Demo mode — simulate probabilities so the UI still works
        rng = np.random.default_rng(abs(hash(text)) % (2**31))
        probs = rng.uniform(0, 1, size=len(LABEL_CLASSES) if LABEL_CLASSES else 18)

    # ── Step 3: Build predictions output ─────────────────────────────────────
    if not LABEL_CLASSES:
        labels_placeholder = [f"Label_{i}" for i in range(len(probs))]
        pairs = sorted(zip(labels_placeholder, probs.tolist()), key=lambda x: -x[1])
    else:
        pairs = sorted(zip(LABEL_CLASSES, probs.tolist()), key=lambda x: -x[1])

    # Predicted labels (above threshold)
    predicted = [(lbl, p) for lbl, p in pairs if p >= THRESHOLD]
    all_scores = pairs  # all 18 sorted by confidence

    # ── Step 4: Format outputs ────────────────────────────────────────────────
    if predicted:
        pred_text = "\n".join(
            f"[+]  {lbl}  ({p*100:.1f}%)" for lbl, p in predicted
        )
    else:
        pred_text = "No syndromic category predicted above threshold.\n(Try lowering the threshold or check the note content.)"

    # Full confidence scores table
    scores_md = "| Category | Confidence |\n|---|---|\n"
    for lbl, p in all_scores:
        filled = int(p * 10)
        bar = "#" * filled + "-" * (10 - filled)
        flag = " [+]" if p >= THRESHOLD else ""
        scores_md += f"| {lbl}{flag} | {bar} {p*100:.1f}% |\n"

    # ── Step 5: Simple word importance (occlusion-based) ─────────────────────
    # Remove one word at a time and see how much the top prediction changes.
    # This is a lightweight alternative to SHAP/LIME for the demo.
    importance_md = ""
    if MODEL_LOADED and predicted:
        words = clean.split()
        if len(words) > 1 and len(words) <= 200:  # skip very long notes for speed
            top_label_idx = LABEL_CLASSES.index(predicted[0][0]) if LABEL_CLASSES else 0
            base_prob = probs[top_label_idx]
            word_scores = []
            for i, word in enumerate(words):
                masked = " ".join(w for j, w in enumerate(words) if j != i)
                inp = tokenizer(masked, truncation=True, max_length=MAX_LENGTH,
                                return_tensors="pt").to(device)
                with torch.no_grad():
                    masked_prob = torch.sigmoid(model(**inp).logits[0][top_label_idx]).item()
                importance = base_prob - masked_prob  # positive = word increases prediction
                word_scores.append((word, importance))

            top_words = sorted(word_scores, key=lambda x: -x[1])[:TOP_N_WORDS]
            importance_md = f"**Top {TOP_N_WORDS} most influential words** for '{predicted[0][0]}':\n\n"
            importance_md += "| Word | Importance |\n|---|---|\n"
            for word, score in top_words:
                direction = "(+)" if score > 0 else "(-)"
                importance_md += f"| `{word}` | {direction} {abs(score)*100:.1f}% |\n"
        else:
            importance_md = "_Word importance skipped (note too long or single word)._"

    return pred_text, scores_md, importance_md


# ── Gradio Interface ──────────────────────────────────────────────────────────
def build_interface():
    """Build and return the Gradio Blocks interface."""

    example_notes = [
        "Patient presented with v+, d+. BAR on exam. TPR normal. Hx of GE. Tx: BID fluids.",
        "Dog with skin lesion on dorsum, pruritic, erythematous. NAD elsewhere. Suspected pyoderma.",
        "Cat showing SOB, auscultation reveals crackles bilaterally. BCS 3/9. PU/PD reported.",
        "Lameness left forelimb. Radiograph shows joint effusion. BCS 5/9. MM pink, CRT <2s.",
        "Ocular discharge, conjunctivitis OS. TPR normal. BAR. Topical treatment prescribed.",
    ]

    with gr.Blocks(title="PetEVAL Syndromic Classifier") as demo:
        gr.Markdown(
            """
            # PetEVAL Veterinary Syndromic Classifier
            **Fine-tuned PetBERT model** predicting ICD-11 syndromic disease categories
            from free-text veterinary consultation notes.

            *Dataset: [SAVSNET/PetEVAL](https://huggingface.co/datasets/SAVSNET/PetEVAL) |
            Model: [SAVSNET/PetBERT](https://huggingface.co/SAVSNET/PetBERT)*
            """
        )

        if not MODEL_LOADED:
            gr.Markdown(
                "> **Demo mode** — model checkpoint not found. "
                "Predictions are simulated. Download the checkpoint from Google Drive "
                f"and place it in `{MODEL_DIR}`."
            )

        with gr.Row():
            with gr.Column(scale=1):
                note_input = gr.Textbox(
                    label="Veterinary Consultation Note",
                    placeholder="Enter free-text vet notes here...\n"
                                "Abbreviations like BAR, NAD, v+, TPR are automatically expanded.",
                    lines=8,
                )
                threshold_slider = gr.Slider(
                    minimum=0.1, maximum=0.9, value=THRESHOLD, step=0.05,
                    label="Prediction Threshold",
                    info="Labels with confidence above this value are predicted.",
                )
                submit_btn = gr.Button("Predict", variant="primary")
                gr.Examples(
                    examples=example_notes,
                    inputs=note_input,
                    label="Example Notes",
                )

            with gr.Column(scale=1):
                pred_output = gr.Textbox(
                    label="Predicted Syndromic Categories",
                    lines=6,
                    interactive=False,
                )
                importance_output = gr.Markdown(label="Word Importance")

        scores_output = gr.Markdown(label="All Confidence Scores")

        # ── Wire up the predict button ─────────────────────────────────────────
        # We re-wrap predict to use the threshold slider value
        def predict_with_threshold(text, thresh):
            global THRESHOLD
            THRESHOLD = thresh
            return predict(text)

        submit_btn.click(
            fn=predict_with_threshold,
            inputs=[note_input, threshold_slider],
            outputs=[pred_output, scores_output, importance_output],
        )

        gr.Markdown(
            """
            ---
            **How it works:**
            1. Veterinary abbreviations are expanded using a domain dictionary
            2. Text is tokenised and passed through fine-tuned PetBERT
            3. A sigmoid activation converts logits to independent probabilities per label
            4. Labels above the threshold are returned as predictions

            **18 ICD-11 Syndromic Categories** covered by this model.
            Bottom 3 labels (blood, pregnancy, perinatal) have limited training data and may have low recall.
            """
        )

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    interface = build_interface()
    interface.launch(
        server_name="0.0.0.0",   # bind to all interfaces so Docker can expose it
        server_port=7860,
        share=False,             # set True to get a public HF Spaces URL
        theme=gr.themes.Soft(),
    )
