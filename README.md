# DA5401 2025 Data Challenge – Final Code

This repository contains a single Kaggle-style notebook (`Final_code.ipynb`) that builds a feature-rich model to predict human evaluation scores for LLM responses on different metrics.

## What this notebook does

- Loads train/test JSON data and precomputed metric-name embeddings from the Kaggle competition dataset paths.  
- Performs data augmentation with:
  - Metric mismatch samples (random wrong metric names, low scores).
  - Response mismatch samples (shuffled responses, low scores).
  - Truncated responses (mid-range scores).  
- Computes simple text statistics such as character and word lengths and their ratios.  
- Vectorizes concatenated prompts and responses using TF‑IDF followed by TruncatedSVD to obtain dense text embeddings.  
- Reduces metric-name embeddings with PCA and aligns each row with its corresponding metric vector.  
- Builds distance features (cosine similarity, L1/L2 distance, dot product) between text and metric embeddings.  
- Computes centroid distance and a margin score based on similarity to all metrics.  
- Assembles the final feature matrix for train and test (scalar stats + distance features + text and metric vectors).  
