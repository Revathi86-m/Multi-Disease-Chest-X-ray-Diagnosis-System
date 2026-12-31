# Multi-Disease-Chest-X-ray-Diagnosis-System
# 🫁 Multi-Disease Chest X-ray Diagnosis — COVID-19 Detection with Deep Learning

> ⚠️ **Medical Disclaimer:** This project is for educational and research purposes only. It is **not** a certified medical device and must **not** be used for real clinical diagnosis or to guide treatment decisions. Always consult a qualified radiologist or physician.

---

## 1. 📌 Project Explanation

Chest X-rays are one of the fastest, cheapest, and most widely available imaging tools for screening lung disease — but reading them accurately still requires a trained radiologist, and in many parts of the world that expertise is scarce or overloaded. This project explores whether a deep-learning model can act as a **first-pass screening assistant**: given a chest X-ray image, it predicts whether the patient is likely **COVID-19 positive** or **Normal**, and — critically — shows *why* it made that decision.

The project is built around three goals:

1. **Accuracy with the right trade-offs.** Missing a COVID case (a false negative) is far more costly than a false alarm, so the model is deliberately tuned to prioritize **recall/sensitivity** for the COVID class over raw accuracy.
2. **Explainability, not a black box.** Every prediction is paired with a **Grad-CAM heatmap** that highlights the lung regions the model actually focused on, so a human can sanity-check the result instead of blindly trusting it.
3. **Usability.** The trained model is wrapped in a simple **Streamlit web app** so a non-technical user can upload an X-ray and get an instant, visual result — no code required.

The end-to-end system covers everything from raw data download to a deployable web application: **data acquisition → preprocessing → model training → evaluation → explainability → deployment.**

---

## 2. 📂 Dataset Information

| | |
|---|---|
| **Name** | COVID-19 Radiography Database |
| **Source** | Kaggle |
| **Link** | https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database |
| **Access method** | Downloaded automatically inside the notebook via `kagglehub` (no manual download needed) |
| **Image format** | PNG chest X-ray images (converted to RGB for the model, since pretrained CNNs expect 3 channels) |

The full dataset actually contains **four** classes:

| Class | Images Available |
|---|---:|
| Normal | 10,192 |
| Lung Opacity | 6,012 |
| Viral Pneumonia | 1,345 |
| COVID | 3,616 |

This project uses only the **`Normal`** and **`COVID`** classes to build a focused **binary screening model** (COVID vs. Normal):

| Class Used | Images | Label |
|---|---:|---:|
| Normal | 10,192 | 0 |
| COVID | 3,616 | 1 |
| **Total** | **13,808** | — |

Note the class imbalance — Normal images outnumber COVID images roughly **2.8 : 1**. This imbalance directly shapes several pipeline decisions described below (weighted loss, lowered decision threshold).

---

## 3. 🔄 Project Pipeline

The notebook is organized as a linear, reproducible pipeline. Each stage below corresponds to a section in `Multi-Disease_Chest_X-ray_Diagnosis.ipynb`.

**Step 1 — Environment Setup**
Import libraries (PyTorch, torchvision, scikit-learn, Pandas, Matplotlib), select the compute device (GPU if available), and fix random seeds for reproducibility.

**Step 2 — Data Acquisition**
Download the COVID-19 Radiography Database from Kaggle via `kagglehub` and inspect the folder structure.

**Step 3 — Data Preparation**
Build a single labeled DataFrame (`image_path`, `label`) from the COVID and Normal image folders, shuffle it, and verify that image paths exist on disk.

**Step 4 — Exploratory Data Analysis (EDA)**
Check class counts/percentages and visualize sample X-ray images to confirm the data looks correct and to understand the class imbalance.

**Step 5 — Train / Validation / Test Split**
Stratified split into training, validation, and test sets so the class ratio is preserved in every split (details in Section 5 below).

**Step 6 — Preprocessing & Augmentation**
Define image transforms: resizing to 224×224, ImageNet normalization, and — for the training set only — random crops, horizontal flips, and small rotations to reduce overfitting.

**Step 7 — Dataset & DataLoader Construction**
Wrap the data in a custom PyTorch `Dataset` class and `DataLoader`s for efficient batched loading (batch size 32).

**Step 8 — Model Architecture**
Load a **ResNet50** pretrained on ImageNet, freeze its convolutional backbone, and replace the final layer with a single-logit output for binary classification.

**Step 9 — Handling Class Imbalance**
Compute a positive-class weight (≈2.82) from the Normal:COVID ratio and use it inside `BCEWithLogitsLoss`, so the model is penalized more heavily for missing COVID cases.

**Step 10 — Training**
Train only the new classifier head with the Adam optimizer (`lr=1e-4`) for 10 epochs. After every epoch, validation recall, precision, F1, and ROC-AUC are computed, and the checkpoint with the best F1-score is saved as `best_model.pth`.

**Step 11 — Evaluation**
Load the best checkpoint and evaluate it on the untouched test set: classification report, confusion matrix, ROC curve, and precision-recall curve.

**Step 12 — Explainability (Grad-CAM)**
Register hooks on the last convolutional block (`layer4[-1]`) and generate Grad-CAM heatmaps that visualize which lung regions drove each prediction. A simple heuristic also converts heatmap coverage into a rough severity label (Minimal / Mild / Moderate / Severe).

**Step 13 — Inference Pipeline**
Package everything (preprocessing → prediction → probabilities → severity → Grad-CAM → timing) into a single reusable function, `predict_single_image()`, that can run independently of the training code.

**Step 14 — Deployment**
Wrap the inference pipeline in a **Streamlit** web application (`app.py`) so users can upload an X-ray image and get an instant prediction with a visual explanation.

```
Raw Images ──▶ Labeled DataFrame ──▶ Stratified Split ──▶ Transforms/Augmentation
     ──▶ ResNet50 (transfer learning) ──▶ Weighted Loss + Training Loop
     ──▶ Best Checkpoint Selection ──▶ Test Evaluation ──▶ Grad-CAM Explainability
     ──▶ Streamlit Web App
```

---

## 4. 🛠️ Technologies Used

| Category | Tools / Libraries |
|---|---|
| **Language** | Python 3.12 |
| **Deep Learning framework** | PyTorch, torchvision |
| **Model architecture** | ResNet50 (ImageNet pretrained, transfer learning) |
| **Data handling** | NumPy, Pandas |
| **Image processing** | Pillow (PIL), OpenCV (Grad-CAM heatmap overlay) |
| **Visualization** | Matplotlib |
| **Evaluation metrics** | scikit-learn (classification report, ROC/PR curves, confusion matrix, calibration curve, Brier score) |
| **Dataset access** | kagglehub |
| **Explainability** | Custom Grad-CAM implementation (forward/backward hooks on `layer4[-1]`) |
| **Web application** | Streamlit |
| **Development environment** | Jupyter / Kaggle Notebook with CUDA GPU acceleration |

---

## 5. 🔀 Data Splitting

The 13,808 labeled images are split into **training / validation / test** sets using a **70% / 15% / 15%** stratified split (`train_test_split` from scikit-learn, `random_state=42` for reproducibility). Stratification ensures the ~74% Normal / ~26% COVID ratio is preserved identically across all three sets.

| Split | Total Images | Normal | COVID | % of Total |
|---|---:|---:|---:|---:|
| **Training**   | 9,665 | 7,134 | 2,531 | 70.0% |
| **Validation** | 2,071 | 1,529 | 542   | 15.0% |
| **Test**       | 2,072 | 1,529 | 543   | 15.0% |
| **Total**      | 13,808 | 10,192 | 3,616 | 100% |

- **Training set** — used to update the model's weights (with augmentation applied).
- **Validation set** — used after every epoch to track metrics, choose the decision threshold, and select the best checkpoint. Never used for weight updates.
- **Test set** — held out completely until final evaluation, giving an unbiased estimate of real-world performance.

---

## 6. 🔑 Important Pipeline Information

A few design decisions are central to how this pipeline behaves, and are worth calling out explicitly:

- **Transfer learning, not training from scratch.** The ResNet50 convolutional backbone is **frozen** — only the final classification layer is trained. This makes training fast (a few minutes per epoch on GPU) and works well with a relatively small, imbalanced medical dataset.
- **Class imbalance is actively corrected**, not ignored. A `pos_weight ≈ 2.82` inside `BCEWithLogitsLoss` makes the loss function penalize missed COVID cases roughly 2.8× more than missed Normal cases, matching the Normal:COVID ratio in the data.
- **The decision threshold is lowered from the default 0.5 to 0.4.** This is not an accident — it's a deliberate choice to increase COVID recall (fewer false negatives) at the cost of more false positives, which is the safer trade-off for a *screening* tool (a false alarm can be checked by a doctor; a missed case cannot).
- **Model selection uses F1-score, not accuracy.** Because the dataset is imbalanced, accuracy alone can be misleading (a model predicting "Normal" for everything would still score ~74% accuracy). The checkpoint saved as `best_model.pth` is the epoch with the **highest validation F1-score** (epoch 8 in this run).
- **Grad-CAM requires a backward pass**, even at inference time. The inference pipeline runs a second (gradient-enabled) forward/backward pass purely to produce the heatmap — this roughly doubles the compute per image compared to a plain prediction, which is reflected in the reported "total pipeline time" vs. "inference time" in the app.
- **The severity label is a heuristic, not a diagnosis.** It's derived from what fraction of the Grad-CAM heatmap is strongly activated, and is meant only to give a rough visual sense of how localized vs. widespread the model's attention is — it has **not** been clinically validated against radiologist severity scoring.
- **All preprocessing must match between training and inference.** The Streamlit app reuses the exact same resize (224×224) and ImageNet normalization used during training/validation — any mismatch here would silently degrade prediction quality.

---

## 7. 🧠 Model & Training Configuration

| Item | Detail |
|---|---|
| **Architecture** | ResNet50 (pretrained on ImageNet) |
| **Transfer learning strategy** | Convolutional backbone frozen; only the final fully-connected layer is trained |
| **Output layer** | Single logit → `nn.Linear(in_features, 1)` (binary classification) |
| **Input size** | 224 × 224 × 3 |
| **Normalization** | ImageNet mean/std (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`) |
| **Augmentation (train only)** | Random resized crop, horizontal flip, ±10° rotation |
| **Loss function** | `BCEWithLogitsLoss` with `pos_weight ≈ 2.82` |
| **Optimizer** | Adam, learning rate `1e-4` (classifier head only) |
| **Batch size** | 32 |
| **Epochs** | 10 |
| **Decision threshold** | 0.4 |
| **Checkpoint selection** | Best validation F1-score → `best_model.pth` |
| **Explainability** | Grad-CAM on `layer4[-1]` |

### Training Curve Summary (10 epochs)

| Epoch | Train Loss | Val Loss | Val Recall | Val Precision | Val F1 | Val AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 1  | 0.9254 | 0.8801 | 0.9022 | 0.4871 | 0.6326 | 0.8916 |
| 3  | 0.7308 | 0.7440 | 0.8764 | 0.5786 | 0.6970 | 0.9099 |
| 7  | 0.6099 | 0.6266 | 0.8930 | 0.5852 | 0.7071 | 0.9222 |
| **8 (best)** | **0.5978** | **0.6106** | **0.8690** | **0.6238** | **0.7263** | **0.9240** |
| 10 | 0.5602 | 0.6122 | 0.9225 | 0.5382 | 0.6798 | 0.9298 |

The checkpoint from **epoch 8** was retained as `best_model.pth` (highest validation F1-score).

---

## 8. 📊 Final Test Set Performance

Evaluated on the held-out **2,072-image** test set (decision threshold = 0.4):

| Metric | Score |
|---|---:|
| **Accuracy** | **83.5%** |
| **Recall (COVID / Sensitivity)** | **86.6%** |
| **Precision (COVID)** | **63.7%** |
| **F1-score (COVID)** | **73.4%** |
| **ROC-AUC** | **92.6%** |
| **Specificity** (final epoch, val set) | 71.9% |
| **Brier Score** (calibration, val set) | 0.126 |

**Per-class classification report:**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Normal | 0.95 | 0.82 | 0.88 | 1,529 |
| COVID  | 0.64 | 0.87 | 0.73 | 543 |
| **Accuracy** | | | **0.84** | 2,072 |
| Macro avg | 0.79 | 0.85 | 0.81 | 2,072 |
| Weighted avg | 0.86 | 0.84 | 0.84 | 2,072 |

**Confusion Matrix (Test Set):**

| | Predicted Normal | Predicted COVID |
|---|---:|---:|
| **Actual Normal** | 1,261 (TN) | 268 (FP) |
| **Actual COVID**  | 73 (FN)    | 470 (TP) |

---

## 9. 📁 Project Structure

```
.
├── Multi-Disease_Chest_X-ray_Diagnosis.ipynb   # Full training & evaluation notebook (documented)
├── app.py                                      # Streamlit diagnostic web application
├── best_model.pth                              # Trained model weights (generated by the notebook)
├── requirements.txt                            # Python dependencies
└── README.md                                   # This file
```

---

## 10. 🚀 How to Run

**1. Set up the folder** — make sure `app.py`, `requirements.txt`, and `best_model.pth` are in the same directory.

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. (Optional) Retrain the model** — open `Multi-Disease_Chest_X-ray_Diagnosis.ipynb` in Jupyter/Kaggle and run all cells to regenerate `best_model.pth`.

**4. Launch the web app**
```bash
streamlit run app.py
```
Open the URL shown in the terminal (typically `http://localhost:8501`) and upload a chest X-ray image to get an instant prediction with a Grad-CAM explanation.

---

## 11. 📈 Suggested Next Steps

- Extend to full **multi-class** classification (Normal / COVID / Lung Opacity / Viral Pneumonia).
- Fine-tune deeper ResNet layers instead of only the classifier head.
- Perform k-fold cross-validation for more robust metric estimates.
- Calibrate probabilities (e.g., temperature scaling) to improve the Brier score.
- Validate against an external, out-of-distribution X-ray dataset.

---

## 12. 📜 License & Acknowledgements

- Dataset: [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) by Tawsifur Rahman et al. — please review the dataset's own license/terms on Kaggle before use.
- Built with PyTorch, torchvision, scikit-learn, and Streamlit.
