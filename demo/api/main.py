"""
FastAPI backend for the PetEVAL veterinary syndromic classifier demo.
Serves the fine-tuned PetBERT model via REST endpoints.

Usage:
    cd demo/api && uvicorn main:app --reload --port 8000
"""

import os
import pickle
import re
import sys

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR  = os.environ.get("MODEL_DIR", "../../models/petbert_checkpoint")
MLB_PATH   = os.environ.get("MLB_PATH",  "../../data/mlb.pkl")
MAX_LENGTH = 512
TOP_N_WORDS = 5

# same abbreviation dict used in preprocessing notebook
VET_ABBREVS = {
    "v+": "vomiting", "d+": "diarrhea",
    "NAD": "no abnormality detected", "BAR": "bright alert responsive",
    "ADR": "not acting normally", "BID": "twice daily",
    "TID": "three times daily", "SID": "once daily",
    "Dx": "diagnosis", "Hx": "history", "Tx": "treatment",
    "GE": "gastroenteritis", "ausc": "auscultation",
    "TPR": "temperature pulse respiration",
    "MM": "mucous membranes", "CRT": "capillary refill time",
    "SOB": "shortness of breath", "PU/PD": "polyuria polydipsia",
    "W/L": "weight loss", "BCS": "body condition score",
}

_abbrev_pattern = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in VET_ABBREVS) + r")\b"
)


def load_model():
    if not os.path.isdir(MODEL_DIR) or not any(
        f.endswith((".json", ".bin", ".safetensors"))
        for f in os.listdir(MODEL_DIR) if os.path.isfile(os.path.join(MODEL_DIR, f))
    ):
        raise FileNotFoundError(
            f"Model checkpoint not found or empty: {MODEL_DIR}\n"
            "Download the petbert_checkpoint folder and place it in models/."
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


try:
    tokenizer, model, mlb, device = load_model()
    MODEL_LOADED = True
    LABEL_CLASSES = list(mlb.classes_)
    print(f"Model loaded from {MODEL_DIR} on {device}")
    print(f"Labels ({len(LABEL_CLASSES)}): {LABEL_CLASSES}")
except FileNotFoundError as e:
    MODEL_LOADED = False
    LABEL_CLASSES = [
        "Certain conditions originating in the perinatal period",
        "Certain infectious or parasitic diseases",
        "Developmental anomalies",
        "Diseases of the blood or blood-forming organs",
        "Diseases of the circulatory system",
        "Diseases of the ear or mastoid process",
        "Diseases of the genitourinary system",
        "Diseases of the immune system",
        "Diseases of the musculoskeletal system or connective tissue",
        "Diseases of the nervous system",
        "Diseases of the respiratory system",
        "Diseases of the skin",
        "Diseases of the visual system",
        "Endocrine, nutritional or metabolic diseases",
        "Injury, poisoning or certain other consequences of external causes",
        "Mental, behavioural or neurodevelopmental disorders",
        "Neoplasms",
        "Pregnancy, childbirth or the puerperium",
    ]
    print(f"WARNING: {e}")
    print("Running in DEMO MODE with simulated predictions.")


def preprocess(text):
    text = _abbrev_pattern.sub(lambda m: VET_ABBREVS[m.group(0)], text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def run_inference(text, threshold=0.5):
    clean = preprocess(text)

    if MODEL_LOADED:
        inputs = tokenizer(
            clean, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits[0]
        probs = torch.sigmoid(logits).cpu().numpy()
    else:
        rng = np.random.default_rng(abs(hash(text)) % (2**31))
        probs = rng.uniform(0, 1, size=len(LABEL_CLASSES))

    pairs = sorted(zip(LABEL_CLASSES, probs.tolist()), key=lambda x: -x[1])
    predicted = [
        {"label": lbl, "confidence": round(p, 4)}
        for lbl, p in pairs if p >= threshold
    ]
    all_scores = [
        {"label": lbl, "confidence": round(p, 4), "predicted": p >= threshold}
        for lbl, p in pairs
    ]

    # occlusion-based word importance
    word_importance = []
    if MODEL_LOADED and predicted:
        words = clean.split()
        if 1 < len(words) <= 200:
            top_label = predicted[0]["label"]
            top_label_idx = LABEL_CLASSES.index(top_label)
            base_prob = probs[top_label_idx]
            word_scores = []
            for i, word in enumerate(words):
                masked = " ".join(w for j, w in enumerate(words) if j != i)
                inp = tokenizer(
                    masked, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
                ).to(device)
                with torch.no_grad():
                    masked_prob = torch.sigmoid(
                        model(**inp).logits[0][top_label_idx]
                    ).item()
                word_scores.append((word, base_prob - masked_prob))

            top_words = sorted(word_scores, key=lambda x: -x[1])[:TOP_N_WORDS]
            word_importance = [
                {"word": w, "importance": round(float(s), 4)} for w, s in top_words
            ]

    return {
        "preprocessed_text": clean,
        "predicted_labels": predicted,
        "all_scores": all_scores,
        "word_importance": word_importance,
        "threshold": threshold,
        "model_loaded": MODEL_LOADED,
    }


app = FastAPI(title="PetEVAL API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str
    threshold: float = 0.5


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL_LOADED,
        "labels": LABEL_CLASSES,
        "device": device if MODEL_LOADED else "n/a",
    }


@app.post("/predict")
def predict(req: PredictRequest):
    if not req.text or not req.text.strip():
        return {"error": "Please enter a consultation note."}
    return run_inference(req.text, req.threshold)


# serve built React frontend if available
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
