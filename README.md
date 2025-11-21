# ✈️ Flight Ranker

## 📘 Introduction

This project builds a **group-wise ranking model** to predict which flight a traveler is most likely to select from a large, noisy [flight-search dataset](https://www.kaggle.com/competitions/aeroclub-recsys-2025/data). Search sessions vary from a few to thousands of options, each with heterogeneous attributes. The goal is to extract clear, usable signal from this complexity and rank flights effectively within each session.

## 📊 Data Analysis

EDA focused on understanding dataset structure and identifying features that needed cleaning or standardization.

### 🗝️ Key findings

- **Feature imbalance**: Many categorical fields (e.g., frequentFlyer) are dominated by a few values, with a long tail of rare categories.
- **Mixed formats**: Several useful features—such as baggage allowance—appear in inconsistent units or encodings and must be unified before modeling.

Full analysis is in `notebooks/analysis.ipynb`.

## 🧠 Proposed Solution

The pipeline converts raw data into clean, model-ready features and trains a **LightGBM LambdaRank** baseline.

### ⚙️ Core steps

- Extract and standardize key signals (pricing, route structure, baggage rules, timing features).
- Group samples by ranker_id so the model learns relative ranking within each search session.
- Train a LambdaRank model with early stopping, group-aware validation, and periodic HitRate@3 evaluation.

### 📂 Solution Structure

```bash
src/
├── data_loader.py            # Load and preprocess dataset
├── feature_engineering.py    # Feature formatting and derived metrics
├── run.py                    # Full pipeline: dataset creation, training, evaluation
├── utils.py                  # Utilities (metrics, logging helpers)
```

## 📈 Results

Performance is evaluated using NDCG (Normalized Discounted Cumulative Gain), which rewards placing the correct flight within the top k positions and smoothly penalizes rankings where it appears lower in the list.

Results on test set:
ndcg@3: 0.764303
ndcg@5: 0.772132

## 🐾 Next Steps

To move beyond a simple baseline and improve ranking performance, several next steps are worth exploring:

- Leverage metadata: The dataset includes a 50GB collection of JSON files containing detailed search context and itinerary descriptors. Mining this metadata could reveal signals missing from the tabular data used in the baseline.
- Enrich airport features: Adding external airport metadata (e.g., proximity to city center, connection reliability, typical delays) could strengthen route-level features. Simple heuristics — like ranking NYC airports by accessibility (LGA > JFK > EWR) — already provide useful priors.
- Model ensembling: Bagging, boosting variations, or blending multiple rankers can help stabilize training and capture complementary decision patterns, especially given the dataset’s noise and variability.

These iterations build on the current baseline and move the model closer to more robust, production-grade ranking performance.
