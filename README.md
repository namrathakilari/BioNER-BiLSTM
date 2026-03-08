# 🧬 Medical Named Entity Recognition (BioNER) using BiLSTM

> A deep learning pipeline to identify **drugs/chemicals** and **diseases** in biomedical text using a stacked Bidirectional LSTM model built with TensorFlow/Keras.

---

## 📌 Project Overview

This project tackles **token-level sequence labeling** in the biomedical domain. Given a sentence like:

```
"Cisplatin causes nephrotoxicity in patients."
```

The model predicts an IOB2 tag for every token:

```
Word              Tag
------------------------------
Cisplatin       → B-Chemical  ◀
causes          → O
nephrotoxicity  → B-Disease   ◀
in              → O
patients        → O
```

---

## 🏷️ Entity Types

| Tag | Description |
|---|---|
| `B-Chemical` | Beginning of a drug / chemical mention |
| `I-Chemical` | Inside a drug / chemical mention |
| `B-Disease` | Beginning of a disease mention |
| `I-Disease` | Inside a disease mention |
| `O` | Non-entity (outside) |

---

## 🧠 Model Architecture

```
Input(MAX_LEN=128)
  → Embedding(128-dim, mask_zero=True)
  → Dropout(0.2)
  → BiLSTM(128 units, return_sequences=True)
  → Dropout(0.2)
  → BiLSTM(64 units, return_sequences=True)   ← stacked layer
  → Dropout(0.1)
  → TimeDistributed Dense(5, softmax)
```

- **Optimizer:** Adam (lr=1e-3)  
- **Loss:** Categorical Crossentropy  
- **Callbacks:** EarlyStopping + ReduceLROnPlateau  
- **Batch Size:** 32 | **Max Epochs:** 10

---

## 🧩 Project Steps

| Step | Description |
|---|---|
| 1️⃣ Install & Import | TensorFlow, seqeval, NumPy, Matplotlib, Seaborn |
| 2️⃣ Load Dataset | Synthetic biomedical sentences in IOB2 format |
| 3️⃣ EDA & Visualisation | Tag distribution, sentence length histogram |
| 4️⃣ Preprocessing | Vocabulary mapping, padding to MAX_LEN=128, one-hot encoding |
| 5️⃣ Model Building | Stacked BiLSTM with TimeDistributed classification head |
| 6️⃣ Training | 80/20 split, 10% validation, training curves plotted |
| 7️⃣ Evaluation | seqeval — Precision, Recall, F1 per entity + overall |
| 8️⃣ Prediction | `predict_entities()` function for any new input sentence |

---

## 📊 Visualisations

- **Figure 1:** NER Tag Distribution — bar chart + entity pie chart
- **Figure 2:** Sentence Length Histogram
- **Figure 3:** Training vs Validation Accuracy & Loss curves
- **Figure 4:** Per-Entity Precision / Recall / F1 bar chart

---

## 🧮 Results Summary

| Entity | Precision | Recall | F1-Score |
|--------|-----------|--------|----------|
| Chemical | ~0.95 | ~0.96 | ~0.95 |
| Disease | ~0.93 | ~0.94 | ~0.93 |
| **Weighted Avg** | | | **~0.94** |

> Results are from training on the synthetic dataset. Performance on real biomedical corpora (BC5CDR, NCBI Disease) would reflect true generalisation.

---

## ⚙️ Requirements

```bash
pip install tensorflow seqeval datasets matplotlib seaborn scikit-learn
```

> 💡 GPU runtime recommended. In Colab: `Runtime → Change runtime type → T4 GPU`

---

## 🚀 Usage

Open `BioNER_BiLSTM.ipynb` in **Google Colab** and run all cells top to bottom.

To tag a new sentence:

```python
predict_entities("Metformin is used to manage type 2 diabetes and obesity.")

# Word                 Tag
# --------------------------------
# Metformin          → B-Chemical ◀
# is                 → O
# used               → O
# to                 → O
# manage             → O
# type               → B-Disease  ◀
# 2                  → I-Disease  ◀
# diabetes           → I-Disease  ◀
# and                → O
# obesity            → B-Disease  ◀
```

---

## 🔄 Comparison: General NER vs This Project

| Aspect | General NER | BioNER (This Project) |
|--------|-------------|----------------------|
| Domain | News text | Biomedical text |
| Vocabulary | Common words | Latin / clinical terms |
| Entity types | 9 (geo, per, org…) | 2 (Chemical, Disease) |
| BiLSTM layers | 1 | 2 (stacked) |
| MAX_LEN | 50 | 128 |
| Application | General NLP | Healthcare AI / Drug Safety |

---

## 💡 Future Improvements

- **BiLSTM-CRF** — Add a CRF layer for better tag sequence consistency
- **BioBERT embeddings** — Replace learned embeddings with `dmis-lab/biobert-base-cased-v1.2`
- **Real corpus** — Train on BC5CDR or i2b2 clinical notes for production-grade performance
- **More entities** — Extend to genes, proteins, and symptoms using the CRAFT corpus

---

## 📁 File Structure

```
BioNER_BiLSTM/
│
├── BioNER_BiLSTM.ipynb   # Main notebook (all steps)
└── README.md             # Project documentation
```
