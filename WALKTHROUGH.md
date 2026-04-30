# Project Walkthrough — Clinical NLP for Veterinary Surveillance

> Written in plain English for someone learning machine learning for the first time.
> Every technical term is explained when first introduced.
> Every transformation shows a before and after example.

---

## 1. PROJECT SUMMARY

### What this project does in simple terms

Imagine a veterinarian sees 50 patients a day. After each visit they type a short note
into a computer — something like:

> "Dog came in with v+, d+. BAR on exam. Suspected GE. Tx: BID fluids."

This note is written in free-form English, full of abbreviations, shorthand, and medical
jargon. No two vets write the same way.

This project trains a computer program to **read these notes automatically and label
them with the correct disease categories** — for example, flagging the note above as
belonging to the "Certain infectious or parasitic diseases" category.

The disease categories come from a global standard called 


**ICD-11** (International
Classification of Diseases, 11th edition). There are 18 possible categories in this
dataset, and a single note can belong to more than one at the same time (for example,
a dog with an ear infection and a skin rash would get two labels).

This type of problem is called **multi-label text classification**: "multi-label" because
a note can have several labels at once, and "text classification" because the input is
free text and the output is a category.

### Why it matters

Veterinary clinics generate millions of consultation notes every year. If you can read
and categorise them automatically you can:

- Track disease outbreaks across a region in near-real-time
- Spot clusters of unusual illness (for example, many dogs vomiting near a specific park)
- Feed data into public health surveillance systems that link animal disease to human disease
- Save vets hours of manual paperwork

This is exactly the kind of work done by **SAVSNET** (Small Animal Veterinary Surveillance
Network), a UK-based research programme that collects data from thousands of vet practices.

### What the final output is

| Output | Description |
|--------|-------------|
| **Best model (PetBERT)** | A fine-tuned language model that reads a vet note and outputs a list of ICD-11 disease categories. Macro F1 score = 0.8215 on the held-out test set. |
| **Baseline models** | TF-IDF + Logistic Regression (Macro F1 = 0.5544) and TF-IDF + LinearSVC (Macro F1 = 0.5269) for comparison. |
| **Evaluation figures** | Charts and heatmaps showing how well each model performs on each of the 18 disease categories. |
| **Demo app** | A web interface where you can type a vet note and see the predicted categories instantly (demo/app.py). |

---

## 2. DATASET JOURNEY

### Where the raw data comes from

The data comes from **SAVSNET/PetEVAL**, a dataset published by the SAVSNET research
consortium and hosted on HuggingFace Hub (a popular platform for sharing machine
learning datasets and models). The dataset is "gated" — you need to request access
and be approved before you can download it. Access is granted via a HuggingFace
account token stored as the environment variable `HF_TOKEN`.

### What the raw data looks like before any processing

Each row in the raw data is one veterinary consultation. The columns are:

| Column | What it contains | Example |
|--------|-----------------|---------|
| `id` | Unique record number | `1111025` |
| `sentence` | The free-text consultation note written by the vet | `"Booster: hc satis. O no concerns. Ce NAD. Unable to check teeth due to muzzle..."` |
| `icd_label` | A list of ICD-11 category names that apply to this note | `['Mental, behavioural or neurodevelopmental disorders']` |
| `disease` | Disease words found in the note, with their position (character offset) | `[{'entity': 'otitis', 'start': 179, 'end': 185, 'label': 'DISEASE'}]` |
| `annonymisation` | Names or addresses that were replaced for privacy (empty in this release) | `[]` |

A real raw row looks like this:

```
id: 3938657
sentence: "Came in for 6 month HPC check. BAR Hr=100 mm=pink CRT=1 ab palp NAD
           and chest clear, skin tent ok. Overweight. Vaccinated with Nobivac KC.
           Dispensed endectrid and quantex. Moderate otitis. May need treatment
           but cleaning only for the moment. Advised weight clinic with nurses."
icd_label: ['Certain infectious or parasitic diseases',
            'Endocrine, nutritional or metabolic diseases',
            'Diseases of the ear or mastoid process']
disease: [{'entity': 'otitis', 'start': 179, 'end': 185, 'label': 'DISEASE'}]
```

Notice that the `icd_label` column is a Python list stored as a plain text string
inside the CSV file — it looks like `"['label 1', 'label 2']"` with quotation marks
around the whole thing. The code has to convert it back to a real list using a
function called `ast.literal_eval` before it can be used.

### How many records we started with

The public PetEVAL release contains **4,999 records** in its test split.
(Only the test split is publicly available; the full training set is held by the
SAVSNET consortium and requires a separate data-sharing agreement.)

### How many we kept after dropping empty labels

**1,198 records** (about 24%) had an empty `icd_label` — the list was blank,
meaning no category had been assigned. A blank label is useless for training a
classifier, so those records were removed.

That left **3,801 records** with at least one ICD-11 label. This is our working dataset.

```
4,999 total records
- 1,198 records with no labels
= 3,801 usable records
```

### How the data was split

The 3,801 records were divided into three groups:

| Split | Records | Percentage | Purpose |
|-------|---------|-----------|---------|
| **Train** | 2,639 | 69.4% | The model learns from these records |
| **Validation** | 585 | 15.4% | Used during training to check progress and stop early if performance stops improving |
| **Test** | 577 | 15.2% | Held completely separate; only used at the very end to report final performance |

The split used a technique called **iterative stratification** (from the
`iterative-stratification` library, implementing the Sechidis 2011 algorithm).
Ordinary random splitting works fine for single-label problems, but when each
record can have multiple labels the rare labels can end up entirely in one split
by chance. Iterative stratification works harder to ensure each of the 18 labels
appears in roughly the same proportion in train, validation, and test.

A fixed **random seed of 42** was set so the split is identical every time the
code is run (reproducibility).

### What the 18 ICD-11 labels are

These are chapters from the WHO's International Classification of Diseases:

| # | Label | Records in training set |
|---|-------|------------------------|
| 0 | Certain conditions originating in the perinatal period | ~19 |
| 1 | Certain infectious or parasitic diseases | ~925 |
| 2 | Developmental anomalies | ~66 |
| 3 | Diseases of the blood or blood-forming organs | ~33 |
| 4 | Diseases of the circulatory system | ~127 |
| 5 | Diseases of the ear or mastoid process | ~360 |
| 6 | Diseases of the genitourinary system | ~234 |
| 7 | Diseases of the immune system | ~300 |
| 8 | Diseases of the musculoskeletal system or connective tissue | ~506 |
| 9 | Diseases of the nervous system | ~105 |
| 10 | Diseases of the respiratory system | ~242 |
| 11 | Diseases of the skin | ~712 |
| 12 | Diseases of the visual system | ~444 |
| 13 | Endocrine, nutritional or metabolic diseases | ~213 |
| 14 | Injury, poisoning or certain other consequences of external causes | ~445 |
| 15 | Mental, behavioural or neurodevelopmental disorders | ~327 |
| 16 | Neoplasms | ~349 |
| 17 | Pregnancy, childbirth or the puerperium | ~25 |

### Which labels are rare and why that matters

Look at the bottom of the table. The three rarest labels in the whole dataset are:

- **Perinatal conditions** — about 27 total records (19 in training)
- **Pregnancy, childbirth or puerperium** — about 36 total records (25 in training)
- **Blood or blood-forming organs** — about 47 total records (33 in training)

Compare those to the most common label, "Certain infectious or parasitic diseases,"
which appears in about 1,321 records.

**Why does this matter?**
A machine learning model learns by seeing examples. If a model only sees 19 examples
of perinatal conditions, it has very little to learn from. It is much easier for the
model to just predict "not perinatal" for every record and still be right 99% of the
time (because 99% of records genuinely are not perinatal). This is called the
**class imbalance problem**.

To fight this problem we use two strategies:
1. **Class weights** — tell the model's loss function "mistakes on rare classes count
   much more than mistakes on common classes" (explained in detail in Section 3).
2. **Weighted loss function** — during transformer training we use `BCEWithLogitsLoss`
   with `pos_weight` set to the class weights, so misclassifying a rare-label record
   incurs a heavier penalty.

### How the .csv files were created and why they are used

Every notebook in this project saves its outputs to `.csv` files in the `data/`
folder. This design choice is deliberate:

- **Reproducibility**: Any notebook can be re-run independently without re-running all
  the earlier ones. For example, you can re-run the SVC baseline (notebook 04) without
  repeating the slow preprocessing step in notebook 02.
- **Portability**: The transformer notebooks run on Google Colab (a cloud GPU service)
  because they need a graphics card that most laptops don't have. The CSV files can be
  uploaded to Google Drive and loaded directly inside Colab.
- **Inspection**: CSV files are human-readable in any spreadsheet program, making it
  easy to spot errors or understand what the data looks like at each stage.

The processed CSV files are also used by the pickled (saved) objects `mlb.pkl`
(the label encoder) and `class_weights.pkl` (the imbalance weights), which are
loaded by every downstream notebook to ensure consistency.

---

## 3. DATA TRANSFORMATION STEP BY STEP

### What the raw sentence column looks like before preprocessing

Here is a real row from the raw training data:

```
"Came in for 6 month HPC check. BAR Hr=100 mm=pink CRT=1 ab palp NAD
 and chest clear, skin tent ok. Overweight. Vaccinated with Nobivac KC.
 Dispensed endectrid and quantex. Moderate otitis. May need treatment
 but cleaning only for the moment. Advised weight clinic with nurses.
 Can try satienty support."
```

Problems with this raw text:
- `BAR` means "bright, alert, responsive" but looks like the English word "bar"
- `CRT` means "capillary refill time" — a heart health measure
- `NAD` means "no abnormality detected"
- `mm` means "mucous membranes" (not millimetres)
- Mixed capitalisation throughout
- Inconsistent spacing

A machine learning model that has never seen veterinary notes will not know what
any of these abbreviations mean, which hurts its ability to understand the text.

### What veterinary abbreviations were expanded and why

A dictionary of 20 common veterinary abbreviations was compiled manually by studying
the dataset. Each abbreviation was expanded to its full English form:

| Abbreviation | Expanded form |
|-------------|---------------|
| `v+` | vomiting |
| `d+` | diarrhea |
| `NAD` | no abnormality detected |
| `BAR` | bright alert responsive |
| `ADR` | not acting normally |
| `BID` | twice daily |
| `TID` | three times daily |
| `SID` | once daily |
| `Dx` | diagnosis |
| `Hx` | history |
| `Tx` | treatment |
| `GE` | gastroenteritis |
| `ausc` | auscultation |
| `TPR` | temperature pulse respiration |
| `MM` | mucous membranes |
| `CRT` | capillary refill time |
| `SOB` | shortness of breath |
| `PU/PD` | polyuria polydipsia |
| `W/L` | weight loss |
| `BCS` | body condition score |

The replacement uses **word-boundary matching** (a regular expression pattern called
`\b`). This means `BAR` is only replaced when it appears as a complete word. The word
`BARKING` would not be affected, and neither would `embarrass`.

**Why expand abbreviations?**
General-purpose language models like DistilBERT were trained on Wikipedia and book text,
not on veterinary records. They have never seen `BAR` meaning "bright alert responsive."
Expanding the abbreviation gives these models a fighting chance at understanding the text.

**Did it actually help?**
Interestingly, for the two classical (non-neural) baseline models — Logistic Regression
and LinearSVC — abbreviation expansion made **zero difference** to the final scores.
Both models produced identical results with and without expansion. This suggests those
models learned to ignore or work around the abbreviations naturally. However, expansion
was kept for the transformer models where it may help the tokeniser produce cleaner
sub-word tokens.

### What the text looks like AFTER cleaning

**BEFORE** (raw text with abbreviations):
```
Patient presented with v+, d+. BAR on exam. TPR normal. Tx: BID medication.
```

**AFTER** (abbreviations expanded, then lowercased and whitespace normalised):
```
patient presented with vomiting, diarrhea. bright alert responsive on exam.
temperature pulse respiration normal. treatment: twice daily medication.
```

The steps applied in order:
1. **Abbreviation expansion** — replace each known abbreviation using the dictionary above
2. **Lowercase** — convert all characters to lower case (so "Skin" and "skin" are treated identically)
3. **Whitespace normalisation** — collapse runs of multiple spaces or newlines into a single space, and strip any leading or trailing whitespace

The cleaned text is stored in a new column called `text_clean`. The original `sentence`
column is kept unchanged so you can always compare the two.

A real example from the actual training data:

**ORIGINAL:**
```
Booster: hc satis. O no concerns. Ce NAD. Unable to check teeth due to muzzle
but O not concerned himself, no bad breath...
```

**CLEANED:**
```
booster: hc satis. o no concerns. ce no abnormality detected. unable to check
teeth due to muzzle but o not concerned himself, no bad breath...
```

### How the icd_label column was transformed using MultiLabelBinarizer

**The problem:** Machine learning models work with numbers, not text. We need to convert
the label list `['Diseases of the skin', 'Neoplasms']` into numbers.

**The tool:** `MultiLabelBinarizer` from scikit-learn. Think of it as creating a
checklist with one checkbox per possible label. If a record belongs to that category,
the box is checked (1). If not, it stays unchecked (0).

**BEFORE** (what the `icd_label` column contains):
```python
['Certain infectious or parasitic diseases', 'Endocrine, nutritional or metabolic diseases',
 'Diseases of the ear or mastoid process']
```

**AFTER** (18 new binary columns are added, one per label):
```
Certain conditions originating in the perinatal period     → 0
Certain infectious or parasitic diseases                   → 1  ✓
Developmental anomalies                                    → 0
Diseases of the blood or blood-forming organs              → 0
Diseases of the circulatory system                         → 0
Diseases of the ear or mastoid process                     → 1  ✓
Diseases of the genitourinary system                       → 0
Diseases of the immune system                              → 0
Diseases of the musculoskeletal system or connective tissue→ 0
Diseases of the nervous system                             → 0
Diseases of the respiratory system                         → 0
Diseases of the skin                                       → 0
Diseases of the visual system                              → 0
Endocrine, nutritional or metabolic diseases               → 1  ✓
Injury, poisoning or certain other consequences...         → 0
Mental, behavioural or neurodevelopmental disorders        → 0
Neoplasms                                                  → 0
Pregnancy, childbirth or the puerperium                    → 0

Full vector: [0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
```

**Critical rule:** The `MultiLabelBinarizer` is **fitted only on the training data**,
then used to transform validation and test. This prevents "label leakage" — if we
fitted on all data including the test set, the model could theoretically gain
information about the test labels, which would be cheating.

After this step, each processed DataFrame has shape:
- Train: 2,639 rows × 24 columns (6 metadata columns + 18 label columns)
- Validation: 585 rows × 24 columns
- Test: 577 rows × 24 columns

### What class weights are and why we calculated them

**The problem:** The "Certain infectious or parasitic diseases" label appears in ~925
training records. The "Perinatal conditions" label appears in only ~19. If the model
makes an error on perinatal conditions the default loss function treats it as equally
bad as an error on infectious diseases. But getting perinatal right is much harder,
and rare labels matter for surveillance purposes.

**The solution:** Assign a **weight** to each label. The higher the weight, the more
the model is penalised for getting that label wrong.

The formula used is: `weight = total_records / (number_of_classes × count_of_this_label)`

This is the `'balanced'` strategy from `sklearn.utils.class_weight.compute_class_weight`.

The actual weights computed from the training data:

| Weight | Label |
|--------|-------|
| **69.45** | Certain conditions originating in the perinatal period (rarest) |
| **52.78** | Pregnancy, childbirth or the puerperium |
| **39.98** | Diseases of the blood or blood-forming organs |
| 19.99 | Developmental anomalies |
| 12.57 | Diseases of the nervous system |
| ... | ... |
| 1.85 | Diseases of the skin |
| **1.43** | Certain infectious or parasitic diseases (most common) |

In plain English: making a mistake on a perinatal record is penalised **49× more**
than making a mistake on an infectious disease record. This pushes the model to learn
the rare labels even when they are hard.

These weights are saved to `data/class_weights.pkl` and loaded by the transformer
training notebooks running on Google Colab.

---

## 4. SYNDROMIC CLASSIFICATION

### What exactly we are trying to predict

Given one veterinary consultation note (free text), predict which subset of the 18
ICD-11 disease categories apply to that note. The output is a binary vector of length
18 where a 1 means "yes, this category applies" and a 0 means "no."

This is the main task of the project. We tried five different models, from simple to
sophisticated.

### How TF-IDF works in simple terms

**TF-IDF** stands for "Term Frequency — Inverse Document Frequency." It turns text
into a table of numbers.

**Step 1 — Vocabulary building.** The algorithm reads all training documents and builds
a vocabulary of up to 50,000 words (and two-word pairs, called bigrams). For example:
`["skin", "lesion", "ear", "infection", "skin lesion", "ear infection", ...]`

**Step 2 — TF (Term Frequency).** For each document and each word in the vocabulary,
count how many times that word appears in that document. Common words like "the" and
"is" appear everywhere, so they get high counts — but that doesn't mean they are useful.

**Step 3 — IDF (Inverse Document Frequency).** Words that appear in almost every
document (like "the," "is," "patient") carry less information than words that appear
rarely (like "otitis," "neoplasm"). IDF gives rare words a higher score and common
words a lower score.

**Step 4 — Multiply TF × IDF.** The final number for each word in each document
combines how often the word appears in that document (TF) with how distinctive that
word is across all documents (IDF).

**Result:** Each document is now a row of 50,000 numbers. Most of the numbers are zero
(the document doesn't contain most words). This is a "sparse" representation.

**Settings used:**
- `max_features=50,000` — only keep the 50,000 most informative words
- `ngram_range=(1,2)` — include individual words AND two-word phrases
- `min_df=2` — a word must appear in at least 2 documents to be included
- `sublinear_tf=True` — apply a logarithm to the term frequencies to reduce the
  extreme influence of very frequent words

### How LinearSVC works in simple terms

**LinearSVC** (Linear Support Vector Classifier) finds the best straight dividing line
(or hyperplane in high-dimensional space) between two groups.

Imagine you plot all documents in a 50,000-dimensional space where each axis is one
TF-IDF feature. Documents about ear disease cluster in one region; documents about skin
disease cluster in another. LinearSVC finds the line that separates "ear disease" from
"not ear disease" with the maximum possible gap (called the "margin") on either side.

Because we have 18 labels (not just 2), we use a strategy called **One-vs-Rest (OvR)**:
we train 18 separate LinearSVC models, one per label. Each model answers the binary
question "does this record belong to this label or not?"

**Logistic Regression vs. SVC in our setup:** The maximum-margin objective makes SVC
more robust when the dividing boundary is unclear, and with sparse TF-IDF features in
50,000 dimensions this can help considerably. In our runs the two sparse models end up
essentially tied, with Logistic Regression at Macro F1 0.5544 and LinearSVC at 0.5269;
the differences in their micro-F1 (0.7210 vs. 0.7254) are also small.

### How the transformer models work differently

TF-IDF + SVC treats text as a "bag of words" — the order doesn't matter and context
is mostly ignored. The phrase "no pain" and "pain" would produce very similar TF-IDF
vectors even though they mean opposite things.

**Transformer models** (like BERT and its variants) read text sequentially and use a
mechanism called **self-attention** to understand how each word relates to every other
word in the sentence. The word "pain" in "no pain" gets a very different internal
representation from "pain" in "severe pain" because the transformer sees the surrounding
words.

The transformer models used in this project are all **pre-trained** — they were already
trained on enormous amounts of text before we touched them. We then **fine-tune** them:
we take the pre-trained model and train it further on our veterinary data, adjusting
its parameters slightly to specialise for our task. This is called **transfer learning**.

The three transformer models used, from least to most domain-specific:

| Model | Pre-training data | Test Macro F1 |
|-------|------------------|---------------|
| **DistilBERT** | Wikipedia + BookCorpus (general English) | 0.6880 |
| **BioBERT** | PubMed abstracts + medical papers (human biomedical) | 0.7108 |
| **PetBERT** | SAVSNET veterinary records (vet-specific) | **0.8215** |

The pattern is clear: the closer the pre-training data is to veterinary consultation
notes, the better the model performs. PetBERT was pre-trained directly on the same
type of data it is now being asked to classify, which gives it a huge advantage.

### What each model file does

| Notebook | What it does |
|----------|-------------|
| [notebooks/03_baseline_logreg.ipynb](notebooks/03_baseline_logreg.ipynb) | Trains TF-IDF + Logistic Regression. Runs an ablation (comparison with/without abbreviation expansion). Saves results to `results/logreg_results.json`. |
| [notebooks/04_baseline_svc.ipynb](notebooks/04_baseline_svc.ipynb) | Trains TF-IDF + LinearSVC. Same ablation. Saves results to `results/svc_results.json`. This is the primary baseline against which transformers are measured. |
| [notebooks/05_train_distilbert.ipynb](notebooks/05_train_distilbert.ipynb) | Fine-tunes `distilbert-base-uncased` (66M parameters). Runs on Google Colab with T4 GPU. Saves checkpoint and results. |
| [notebooks/06_train_biobert.ipynb](notebooks/06_train_biobert.ipynb) | Fine-tunes `dmis-lab/biobert-base-cased-v1.2` (110M parameters, trained on PubMed). Same setup as DistilBERT notebook. |
| [notebooks/07_train_petbert.ipynb](notebooks/07_train_petbert.ipynb) | Fine-tunes `SAVSNET/PetBERT` (gated model, pretrained on vet records). Best performing model. |
| [notebooks/08_evaluate.ipynb](notebooks/08_evaluate.ipynb) | Loads results from all five models and produces comparison charts, heatmaps, and per-class breakdowns saved to `results/figures/`. |

**Shared training settings for all three transformer models:**
- Maximum text length: 512 tokens (if a note is longer it is truncated)
- Batch size: 16 documents processed at once
- Learning rate: 0.00002 (2e-5)
- Training for up to 10 epochs (one "epoch" = the model sees every training record once)
- Early stopping: if validation macro F1 does not improve for 3 consecutive epochs, training stops to prevent overfitting
- Loss function: `BCEWithLogitsLoss` (Binary Cross-Entropy) with the class weights applied via `pos_weight`

---

## 5. EVALUATION

### What each metric measures in one sentence each

| Metric | What it measures |
|--------|-----------------|
| **Macro F1** | Average F1 score across all 18 labels, treating each label equally regardless of how common it is. |
| **Weighted F1** | Average F1 score weighted by how many records have that label (so common labels matter more). |
| **Hamming Loss** | The fraction of individual label predictions that are wrong (lower is better; 0.0 = perfect). |
| **Subset Accuracy** | The fraction of records where every single label prediction is exactly right (the strictest possible measure for multi-label problems). |
| **F1 score (for one label)** | The harmonic mean of Precision and Recall: F1 = 2 × (P × R) / (P + R). Balances "don't miss positives" with "don't flag too many false positives." |
| **Precision** | Of all records the model predicted as positive for this label, what fraction actually were? |
| **Recall** | Of all records that truly have this label, what fraction did the model correctly identify? |

### Why macro F1 is the primary metric

The project uses **Macro F1** as its headline metric for a good reason: it treats all
18 labels equally.

Consider this alternative: if you use Weighted F1, a model that is excellent at
predicting the 5 most common labels but terrible at all rare labels can still score
high — because the common labels dominate the average. For veterinary surveillance,
**you care equally about detecting every category**, including the rare ones. A disease
outbreak in a rare category is not less important just because it is rare.

Macro F1 forces the model to do well across all 18 categories. A bad score on perinatal
conditions (even though there are few examples) drags the overall Macro F1 down,
which is exactly the right incentive.

### What the confusion matrix tells us

For each of the 18 labels independently, we can look at a 2×2 table:

```
                    Predicted: NO    Predicted: YES
Actual: NO         True Negative    False Positive  (model wrongly said YES)
Actual: YES        False Negative   True Positive   (model correctly said YES)
                   (model missed it)
```

The per-class F1 heatmap in `results/figures/per_class_f1_heatmap.png` shows the F1
score for each of the 5 models × 18 labels in a colour grid. Dark red means poor
performance; bright yellow means excellent. Looking at this heatmap you can immediately
see:
- All models struggle with blood disorders, perinatal conditions, and developmental anomalies
- PetBERT is consistently the brightest across all labels
- The improvement from DistilBERT to BioBERT to PetBERT is visible as a gradual brightening

**Final test set results summary:**

| Model | Macro F1 | Secondary F1 |
|-------|----------|--------------|
| Logistic Regression | 0.5544 | 0.7210 (micro) |
| LinearSVC | 0.5269 | 0.7254 (micro) |
| DistilBERT | 0.6880 | 0.7534 (weighted) |
| BioBERT | 0.7108 | 0.7808 (weighted) |
| **PetBERT** | **0.8215** | **0.8655 (weighted)** |

(Sparse baselines log micro-F1; transformer runs log weighted-F1. Macro F1 is the
primary, directly-comparable metric across families.)

PetBERT outperforms the best classical baseline (Logistic Regression) by **+26.7
percentage points** (0.8215 − 0.5544 = 0.2671) and DistilBERT by **+13.4 pp**. These
are large improvements, consistent with the story that domain-specific pretraining
matters more than raw model size on this corpus.

---

## 6. HOW TO RUN THE PROJECT

### Exact order of notebooks to run

Run the notebooks in numbered order. Each one depends on the outputs of the previous ones.

| Step | Notebook | Where to run | What it produces |
|------|----------|-------------|-----------------|
| 1 | [notebooks/01_prepare_data.ipynb](notebooks/01_prepare_data.ipynb) | Local | `data/train.csv`, `data/val.csv`, `data/test.csv` |
| 2 | [notebooks/02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb) | Local | `data/train_processed.csv`, `data/val_processed.csv`, `data/test_processed.csv`, `data/mlb.pkl`, `data/class_weights.pkl` |
| 3 | [notebooks/03_baseline_logreg.ipynb](notebooks/03_baseline_logreg.ipynb) | Local | `results/logreg_results.json`, `results/figures/logreg_per_class_f1.png` |
| 4 | [notebooks/04_baseline_svc.ipynb](notebooks/04_baseline_svc.ipynb) | Local | `results/svc_results.json`, `results/figures/svc_per_class_f1.png` |
| 5 | [notebooks/05_train_distilbert.ipynb](notebooks/05_train_distilbert.ipynb) | **Google Colab (GPU)** | `models/distilbert/`, `results/distilbert_results.json` |
| 6 | [notebooks/06_train_biobert.ipynb](notebooks/06_train_biobert.ipynb) | **Google Colab (GPU)** | `models/biobert/`, `results/biobert_results.json` |
| 7 | [notebooks/07_train_petbert.ipynb](notebooks/07_train_petbert.ipynb) | **Google Colab (GPU)** | `models/petbert/`, `results/petbert_results.json` |
| 8 | [notebooks/08_evaluate.ipynb](notebooks/08_evaluate.ipynb) | Local | All figures in `results/figures/` |

### Which ones run locally vs on Colab

**Run locally** (on your own laptop/desktop):
- Notebooks 01, 02 — these only involve downloading data, pandas, and sklearn; no GPU needed
- Notebooks 03, 04 — TF-IDF + classical models are fast on CPU
- Notebook 08 — evaluation is just loading JSON files and making plots

**Run on Google Colab** (free cloud GPU):
- Notebooks 05, 06, 07 — transformer models require a GPU; training on CPU would take days instead of hours

To use Colab for the transformer notebooks:
1. Upload the processed CSV files and `class_weights.pkl` to Google Drive
2. Open the notebook in Colab
3. Mount Google Drive so the notebook can read the data
4. Set your HuggingFace token in Colab's Secrets manager (for the gated PetBERT model)
5. Run all cells — the Colab T4 GPU handles the heavy computation

### What output to expect from each notebook

**Notebook 01:** Prints record counts at each step (4,999 → 3,801 after filtering).
Shows class distribution. Saves three CSV files.

**Notebook 02:** Prints "Config loaded," "Imports OK," shape of each DataFrame.
Shows before/after text examples. Prints the 18 class labels. Prints class weights
sorted from highest (rarest) to lowest (most common). Saves five files.

**Notebooks 03 & 04:** Print F1 scores at each step of the ablation. Print the final
classification report showing per-class precision, recall, and F1. Print overall
Macro F1 and Micro F1. Save JSON and PNG files.

**Notebooks 05, 06, 07:** Print a training log showing validation Macro F1 at the end
of each epoch. Training stops early if no improvement for 3 epochs. Print final test
set metrics. Save model checkpoint and results JSON. Typical output looks like:
```
Epoch 1: val_macro_f1 = 0.4512
Epoch 2: val_macro_f1 = 0.6103
Epoch 3: val_macro_f1 = 0.7234
...
Epoch 7: val_macro_f1 = 0.8291 (early stop triggered)
Test Macro F1: 0.8215
```

**Notebook 08:** Loads all five results JSON files. Prints a comparison table. Saves
9 PNG figures to `results/figures/`. Each figure prints a confirmation message.

---

## 7. KNOWN LIMITATIONS

### Why the bottom 3 labels will have low F1

The three rarest labels — blood disorders (~33 training examples), perinatal conditions
(~19), and pregnancy (~25) — will always have poor F1 scores regardless of the model.

Here is why. Imagine teaching a student to recognise a type of bird they have only
seen 19 photographs of, while also teaching them about a bird they have seen 925
photographs of. The student will naturally be much better at recognising the common
bird. Adding a higher penalty for getting the rare bird wrong (class weights) helps,
but cannot fully compensate for the lack of training examples.

**PetBERT's F1 scores on the three rarest labels:**
- Blood disorders: 0.57 (vs. 0.95 for visual system diseases)
- Developmental anomalies: 0.33
- Perinatal conditions: 0.80 (actually reasonable, thanks to class weighting)

### What the impact of having only 3,801 records is

Modern deep learning models like BERT are designed to work with datasets of tens or
hundreds of thousands of examples. Working with only 3,801 records means:

- The model sees each record many times per epoch, making it prone to **overfitting**
  (memorising training data rather than learning general patterns). Early stopping
  mitigates this but does not eliminate it.
- Rare labels (fewer than 50 examples) are genuinely unreliable to train on.
- The validation set is small (585 records), so validation metrics have higher variance —
  a change of ±0.01 in validation F1 might be noise, not a real signal.
- Results might not generalise perfectly to records from other veterinary practices,
  different regions, or different years.

### What would improve if the full dataset arrives

The SAVSNET consortium holds the full dataset with many more records. If that data
became available:

1. **More training data** → all models improve, especially on rare labels
2. **Cross-practice generalisation** → models could be tested on records from different
   clinics, testing robustness to different writing styles
3. **Better hyperparameter tuning** → with more data, you can afford to try more
   settings without overfitting
4. **Ensemble models** → combining predictions from PetBERT and BioBERT could push
   Macro F1 higher with minimal extra training cost

Even with the limited public data, this project demonstrates that **domain-specific
pre-trained language models** (PetBERT) dramatically outperform both classical
approaches and general-purpose neural models for veterinary text classification.
The +26.7 percentage point improvement over the best classical baseline (Logistic
Regression) shows the value of language model fine-tuning in specialised clinical
domains.

---

## APPENDIX: KEY FILES AT A GLANCE

```
final-project-group-4/
├── notebooks/
│   ├── 01_prepare_data.ipynb      ← Download & split data
│   ├── 02_preprocessing.ipynb     ← Clean text, encode labels, compute weights
│   ├── 03_baseline_logreg.ipynb   ← TF-IDF + Logistic Regression
│   ├── 04_baseline_svc.ipynb      ← TF-IDF + LinearSVC  ← PRIMARY BASELINE
│   ├── 05_train_distilbert.ipynb  ← Fine-tune DistilBERT (Colab)
│   ├── 06_train_biobert.ipynb     ← Fine-tune BioBERT (Colab)
│   ├── 07_train_petbert.ipynb     ← Fine-tune PetBERT (Colab) ← BEST MODEL
│   └── 08_evaluate.ipynb          ← Compare all models, make figures
│
├── data/
│   ├── train.csv                  ← Raw split (from notebook 01)
│   ├── val.csv
│   ├── test.csv
│   ├── train_processed.csv        ← Clean text + binary labels (from notebook 02)
│   ├── val_processed.csv
│   ├── test_processed.csv
│   ├── mlb.pkl                    ← Fitted MultiLabelBinarizer
│   └── class_weights.pkl          ← Per-class imbalance weights
│
├── models/                        ← Saved model checkpoints (gitignored)
│
├── results/
│   ├── logreg_results.json
│   ├── svc_results.json
│   ├── distilbert_results.json
│   ├── biobert_results.json
│   ├── petbert_results.json
│   └── figures/                   ← All evaluation charts
│
├── demo/
│   └── app.py                     ← Gradio web demo
│
├── src/
│   └── EDA.ipynb                  ← Exploratory data analysis
│
├── requirements.txt               ← Python dependencies
└── Dockerfile                     ← Container for reproducible deployment
```

---

*End of walkthrough. This document covers every step from raw data download to final
evaluation results. For questions about specific implementation details, each notebook
contains markdown cells explaining the logic in depth.*
