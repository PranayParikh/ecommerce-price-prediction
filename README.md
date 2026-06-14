#  Smart Product Pricing — E-commerce Price Prediction

Predicting e-commerce product prices from catalog text and product images using a multimodal ML pipeline.

**Best Result: 49.28% SMAPE** — achieved through systematic experimentation across 10 iterations, improving from a 64% baseline.

---

##  Problem Statement

Given a product's catalog content (title, description, bullet points, pack quantity) and product image, predict its price. This is a regression problem evaluated using **SMAPE (Symmetric Mean Absolute Percentage Error)** — a metric that penalizes errors proportionally, so being wrong on a $5 product is weighted equally to being wrong on a $500 product.

The challenge: pricing is determined by brand tier, quantity, specifications, and category — signals that are partially visible in text and images but require careful feature engineering to extract.

---

##  Approach

A multimodal pipeline combining three types of features:

```
Product Text (catalog_content)
    ├── BERT Embeddings (all-mpnet-base-v2)  →  768 numbers per product
    ├── TF-IDF Features                       →  500 numbers per product
    └── Engineered Numeric Features           →   10 numbers per product

Product Image
    └── EfficientNet-B0 Embeddings            → 1280 numbers per product
                                                ─────────────────────────
                                        Total → 2558 features per product
```

Two models trained on these features, then ensembled:
- **XGBoost** — strong on exact keyword signals and tabular data
- **Neural Network (PyTorch)** — captures complex feature interactions

Final prediction: **70% Neural Network + 30% XGBoost**

---

##  Experiment Results

Each experiment changed exactly one thing — allowing clear measurement of each component's contribution:

| Experiment | Change | Validation SMAPE |
|---|---|---|
| Baseline | BERT (MiniLM) + XGBoost, no log transform | 64.00% |
| + Log Transform | Applied log1p to price target | 57.80% |
| + More Trees | Increased n_estimators to 2000 | 55.46% |
| + Numeric Features | 8 engineered numeric features | 54.58% |
| + TF-IDF (500) | Added TF-IDF keyword features | 53.09% |
| + Better Embeddings | Upgraded MiniLM → mpnet | 52.30% |
| + Text Cleaning | Removed structural labels and boilerplate | 52.25% |
| Neural Network | PyTorch 3-layer network, same features | 50.04% |
| **Ensemble** | **70% NN + 30% XGBoost** | **49.28% ✅** |

**Total improvement: 14.72 percentage points**

---

##  Key Findings

**Log transform was the single biggest win (+6.2%)**
Price distribution is heavily right-skewed (median $14, max $2,796). Without log transform the model optimizes for outliers at the cost of the majority.

**TF-IDF complements BERT (+1.5%)**
BERT captures meaning but misses exact brand name signals. TF-IDF catches that "Dyson" or "Himalaya" specifically correlates with certain price ranges — something semantic models struggle with.

**Images had minimal impact (+0.52% on 21k sample)**
Validated on two sample sizes (5k and 21k). For grocery/personal care products, images are just packaging photos — the text already contains all price-relevant signals (brand, size, quantity). Images would help more for fashion or electronics.

**Neural network beats XGBoost by 2.21%**
Joint learning across all features captures interactions that XGBoost misses when features are simply concatenated.

**Ensembling adds 0.76% over neural network alone**
The two models make different kinds of errors — averaging them cancels noise.

---

##  Tech Stack

| Tool | Purpose |
|---|---|
| `sentence-transformers` | BERT embeddings (all-mpnet-base-v2, Apache 2.0) |
| `torchvision` | EfficientNet-B0 image features (Apache 2.0) |
| `scikit-learn` | TF-IDF, train/val split, label encoding |
| `xgboost` | Gradient boosted tree model |
| `pytorch` | Neural network training |
| `pandas / numpy` | Data manipulation |
| Google Colab T4 GPU | Training environment |

All models are open-source (MIT/Apache 2.0) and under 8B parameters.

---

##  Project Structure

```
├── experiments.ipynb        # Full experiment history — 10 iterations with results
├── final_pipeline.ipynb     # Clean end-to-end pipeline from data to submission
├── methodology.docx         # 1-page approach documentation
└── README.md                # This file
```

### experiments.ipynb
Documents the full journey — each section is one experiment showing what changed and what the SMAPE result was. Useful for understanding the reasoning behind each decision.

### final_pipeline.ipynb
Clean, linear, production-ready code. Run top to bottom to reproduce the final 49.28% result. BERT embeddings auto-load from Google Drive if already generated.

---

##  How To Run

### Prerequisites
```bash
pip install sentence-transformers xgboost torch torchvision scikit-learn pandas numpy
```

### Steps
1. Clone the repo and open `final_pipeline.ipynb` in Google Colab
2. Enable T4 GPU: `Runtime → Change runtime type → T4 GPU`
3. Mount Google Drive when prompted
4. Update file paths in **Section 1** to point to your `train.csv` and `test.csv`
5. Run all cells top to bottom

**Note:** BERT embedding generation (~75k products) takes ~5 minutes on T4 GPU and is saved automatically. Subsequent runs load from Drive and skip generation.

### Expected Runtime
| Step | Time (T4 GPU) |
|---|---|
| BERT Embeddings (first run) | ~5 mins |
| XGBoost Training | ~15 mins |
| Neural Network Training | ~30 mins |
| Generating test_out.csv | ~3 mins |
| **Total** | **~53 mins** |

---

##  What Could Improve This Further

- **Fine-tuned BERT** on product pricing data — general sentence transformers aren't optimized for price signals
- **CLIP for images** — trained on image-text pairs, better aligned with product semantics than EfficientNet
- **External features** — brand tier rankings, category-level price distributions
- **Stacking ensemble** — train a meta-model to learn optimal combination weights instead of fixed 70/30

---

##  Key Learnings

1. **Validate before committing** — tested image features on 5k sample before downloading 75k images. Saved hours when improvement was only 0.5%.
2. **Change one thing at a time** — every experiment changed exactly one variable, making it clear what drove each improvement.
3. **Understand your metric** — SMAPE's proportional penalization means cheap product errors matter as much as expensive ones. This drove the decision to use log transform.
4. **Data ceiling exists** — after ~52% SMAPE, further improvement required fundamentally different data (external brand data, sales history) not just better models.
5. **Ensembling works because models fail differently** — XGBoost and neural networks make complementary errors, so averaging them reduces overall error.
