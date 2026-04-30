# Clinical NLP for Veterinary Surveillance: Multi-Label Syndromic Classification

This project applies clinical Natural Language Processing to veterinary electronic health records drawn from the SAVSNET/PetEVAL dataset. Given free-text consultation narratives written by veterinary practitioners, we frame the problem as **multi-label syndromic classification** — mapping each record to one or more of 18 ICD-11 chapter-level syndromic labels. We evaluate a progression of models ranging from TF-IDF bag-of-words baselines through domain-adapted transformer architectures, culminating in PetBERT, a veterinary-domain BERT model that achieves a Macro F1 of **0.8215** on the held-out test set.

---

## My Contributions

*This project was developed collaboratively as part of my Machine Learning coursework. While exploratory data analysis and the React UI were handled by my teammates (Jingyuan Hou and Shakaib Ahmed Mohammed), my primary responsibilities as the Machine Learning Engineer included:*

- **Baseline Model Development:** Implemented TF-IDF with Logistic Regression and LinearSVC baselines.
- **Transformer Fine-Tuning:** Fine-tuned state-of-the-art transformer models (DistilBERT, BioBERT, PetBERT) for the multi-label classification task.
- **Model Evaluation:** Conducted rigorous evaluation across all models, analyzing Macro F1 and weighted F1 metrics to determine the optimal architecture.

---

## Key Results (Test Set)

Primary comparison metric across all models is **Macro F1** (every label weighted equally, which is appropriate for our long-tailed label distribution).
Sparse baselines also report **micro-F1**, while transformer runs log **weighted-F1**; both are reported below as a secondary family-specific metric.

| Model                                | Macro F1   | Secondary F1          |
| ------------------------------------ | ---------- | --------------------- |
| TF-IDF + Logistic Regression         | 0.5544     | 0.7210 (micro)        |
| TF-IDF + LinearSVC                   | 0.5269     | 0.7254 (micro)        |
| DistilBERT (distilbert-base-uncased) | 0.6880     | 0.7534 (weighted)     |
| BioBERT (biobert-base-cased-v1.2)    | 0.7108     | 0.7808 (weighted)     |
| **PetBERT (SAVSNET/PetBERT)**        | **0.8215** | **0.8655 (weighted)** |

PetBERT, pre-trained on veterinary clinical text, outperforms the general-domain DistilBERT by +13.4 Macro F1 points and the best classical baseline (TF-IDF + Logistic Regression) by +26.7 points.

---

## Repository Structure

```
Clinical-NLP-for-Veterinary-Surveillance/
|-- notebooks/                                   # Jupyter notebooks (run in order)
|   |-- 01_datapipeline & preprocessing.ipynb    # Phase 1+2: load, clean, split data
|   |-- 02_training_baseline_Models.ipynb        # Phase 3: TF-IDF + LogReg and SVC baselines
|   |-- 03_training_transformers.ipynb           # Phase 4: DistilBERT, BioBERT, PetBERT training
|   `-- 04_Evaluation.ipynb                      # Phase 5: unified evaluation + figures
|-- src/
|   `-- EDA.ipynb                                # Exploratory data analysis
|-- demo/
|   |-- api/main.py                              # FastAPI backend
|   |-- frontend/                                # React frontend
|   `-- app.py                                   # Alternative Gradio demo
|-- results/
|   |-- logreg_results.json
|   |-- svc_results.json
|   |-- distilbert_results.json
|   |-- biobert_results.json
|   |-- petbert_results.json
|   `-- figures/                                 # Generated evaluation plots
|-- data/
|   |-- train.csv                                # Processed training split (70%)
|   |-- val.csv                                  # Processed validation split (15%)
|   `-- test.csv                                 # Processed test split (15%)
|-- report/                                      # LaTeX source (ICML 2026 format)
|-- presentation/                                # Slide deck
|-- Dockerfile                                   # Container for reproducible demo deployment
|-- requirements.txt                             # Python dependencies
`-- models/                                      # Git-ignored - saved model checkpoints
```

---

## Quick Links

- **Dataset:** [SAVSNET/PetEVAL on HuggingFace](https://huggingface.co/datasets/SAVSNET/PetEVAL)
- **PetBERT model:** [SAVSNET/PetBERT on HuggingFace](https://huggingface.co/SAVSNET/PetBERT)
- **Overleaf Report:** [View on Overleaf](https://www.overleaf.com/project/69cc2e594f52fbf533eb7548)

---

## Setup

### Prerequisites

- Python 3.10 or later
- A HuggingFace account with access to the SAVSNET/PetEVAL dataset (the dataset is gated; request access on the dataset page before running)

### Install dependencies

```bash
pip install -r requirements.txt
```

### Set your HuggingFace token

The dataset and PetBERT model are gated resources. Export your token before launching any notebook:

```bash
# Linux / macOS
export HF_TOKEN="hf_your_token_here"

# Windows (Command Prompt)
set HF_TOKEN=hf_your_token_here

# Windows (PowerShell)
$env:HF_TOKEN="hf_your_token_here"
```

Alternatively, run `huggingface-cli login` once and the token will be cached automatically.

---

## Reproducing Results

Run the notebooks in the order shown below. Each notebook writes its outputs (processed data, saved models, metrics JSON) to `data/`, `models/`, and `results/` respectively. GPU access is recommended for the transformer notebooks; CPU execution is possible but will be slow.

### Phase 1 and 2 - Data Pipeline and Preprocessing

```
notebooks/01_datapipeline & preprocessing.ipynb
```

Authenticates with HuggingFace Hub using `HF_TOKEN`, loads the SAVSNET/PetEVAL dataset, filters to usable records, applies text normalisation (lower-casing, veterinary abbreviation expansion), constructs the multi-hot label matrix with `MultiLabelBinarizer`, and performs stratified multi-label splitting (70/15/15). Processed splits saved to `data/`.

### Phase 3 - Classical Baselines

```
notebooks/02_training_baseline_Models.ipynb
```

Fits TF-IDF + Logistic Regression and TF-IDF + LinearSVC one-vs-rest classifiers. Results written to `results/logreg_results.json` and `results/svc_results.json`.

### Phase 4 - Transformer Fine-Tuning

```
notebooks/03_training_transformers.ipynb
```

Fine-tunes DistilBERT, BioBERT, and PetBERT sequentially using a shared workflow with weighted BCE loss, early stopping, and fp16 training. Results written to `results/distilbert_results.json`, `results/biobert_results.json`, and `results/petbert_results.json`. PetBERT requires `HF_TOKEN` in the environment.

### Phase 5 - Evaluation and Figures

```
notebooks/04_Evaluation.ipynb
```

Loads all saved results JSON files, computes macro/weighted F1, Hamming loss, and subset accuracy, and generates the comparison figures saved to `results/figures/`.

---

## Running the Demo

The demo has two parts - a FastAPI backend and a React frontend. Open two terminals:

**Terminal 1 - Backend (FastAPI):**

```bash
cd demo/api
pip install fastapi uvicorn transformers torch
python -m uvicorn main:app --reload --port 8000
```

**Terminal 2 - Frontend (React):**

```bash
cd demo/frontend
npm install
npm run dev
```

Then open `http://localhost:5173` in your browser. The app loads the PetBERT checkpoint from `models/petbert_checkpoint/` and returns predicted ICD-11 syndromic labels for any free-text veterinary consultation note.

> **Note:** The `models/petbert_checkpoint/` folder must contain the trained model weights (`model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`). These are not stored in GitHub due to file size. Contact the team to obtain the checkpoint files.

---

## Docker

A `Dockerfile` is included for fully containerised deployment of the Gradio demo.

```bash
# Build the image
docker build -t peteval-nlp .

# Run the container (exposes demo on port 7860)
docker run -p 7860:7860 peteval-nlp
```

The container copies the `demo/` directory and `models/petbert_checkpoint/` folder, installs all dependencies from `requirements.txt`, and starts the Gradio app on container startup. Ensure the `models/petbert_checkpoint/` folder exists locally before building — this is the fine-tuned weights from notebook `03_training_transformers.ipynb` (and also requires `data/mlb.pkl` and `data/class_weights.pkl` from notebooks 01 and 02). Because the checkpoint is several hundred MB it is not stored in git; obtain it from the team's shared Google Drive and place it at `models/petbert_checkpoint/` before running `docker build`.

---

## Data Limitations

The SAVSNET/PetEVAL dataset was released publicly as part of the PetEVAL shared task. The public split contains free-text consultation narratives paired with ICD-11 chapter-level syndromic labels, and that is what we use throughout this project. A few caveats worth stating up front:

- The usable corpus is small (3,801 records after filtering empty-label rows) and drawn entirely from UK-based SAVSNET practices, so generalisation to other regions, languages, or documentation styles is unknown.
- Several ICD-11 chapters are severely under-represented (perinatal, blood, developmental); per-class F1 on those labels is inherently unstable regardless of model.
- All results reported in this repository and in `report/main.tex` refer to this held-out PetEVAL test set only.
