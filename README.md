# IMDB Movie Review Sentiment Analysis (TF-IDF vs. Word2Vec)

End-to-end NLP sentiment analysis project comparing **TF-IDF** and **Word2Vec (Average Word Vectors)** text representations across four classical machine learning classifiers on the **IMDB 50K Movie Reviews** dataset.

## Overview

This study benchmarks **8 models** (2 feature extraction techniques × 4 classifiers) on a balanced stratified subset of 20,000 IMDB movie reviews:

- **Preprocessing Pipeline:** HTML tag & URL/email stripping, contraction expansion (`don't` → `do not`), lowercasing, regex removal of dates, digits, and punctuation, stopword filtering (retaining negation cues: `not`, `no`, `never`, `nor`, `neither`), and WordNet lemmatization.
- **Feature Extraction (fit strictly on training data to prevent leakage):**
  - **TF-IDF:** 5,000 unigram & bigram features with sublinear TF scaling.
  - **Word2Vec + AWV:** 100-dimensional Skip-Gram embeddings averaged per review.
- **Classifiers:** Decision Tree, Random Forest (200 trees), Naive Bayes (`MultinomialNB` for TF-IDF; `GaussianNB` for signed continuous Word2Vec vectors), and K-Nearest Neighbors (`k = 5`).

## Dataset

- **Source:** [Kaggle — IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- **Sampling & Split:** Stratified sample of **20,000 reviews** (`10,000` positive, `10,000` negative) → Stratified **80% train (`16,000`) / 20% test (`4,000`)**, `random_state = 42`.
- Because `IMDB Dataset.csv` (~66 MB) is excluded from Git tracking, download it from Kaggle and place it at `data/IMDB Dataset.csv` before running the notebook.

![Dataset Distribution](figures/data_distribution.png)

## Results (Test Set, N = 4,000)

| Model | TF-IDF Macro F1 | TF-IDF Accuracy | Word2Vec Macro F1 | Word2Vec Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree** | 0.7075 | 0.7075 | 0.7222 | 0.7222 |
| **Random Forest** | 0.8422 | 0.8423 | 0.8382 | 0.8383 |
| **Naive Bayes** | **0.8610** | **0.8610** | 0.7732 | 0.7738 |
| **K-Nearest Neighbors** | 0.7728 | 0.7735 | 0.7946 | 0.7950 |

### Key Takeaways

- **Best Single Model:** **TF-IDF + Multinomial Naive Bayes** achieved the highest test score (**86.10% Accuracy**, **0.8610 Macro F1**) with the fastest training time (`0.02 s`).
- **Most Consistent Model:** **Random Forest** performed strongly on both representations (**84.23%** with TF-IDF and **83.83%** with Word2Vec — the best Word2Vec classifier).
- **TF-IDF vs. Word2Vec (AWV):** TF-IDF outperformed Word2Vec on average (**79.61%** vs. **78.23%** mean accuracy) because explicit sentiment unigrams and bigrams (`not good`, `excellent`, `awful`) retain sharp weights, whereas averaging embeddings across long reviews can dilute polarity cues. However, **KNN (+2.15%)** and **Decision Tree (+1.47%)** benefited significantly from Word2Vec's compact 100-dim dense space over TF-IDF's 5,000-dim sparse matrix.

### Visualizations

![Confusion Matrices](figures/confusion_matrices.png)

![Model Performance Comparison](figures/model_comparison.png)

## Project Structure

```text
imdb-sentiment-analysis-nlp/
├── data/
│   └── README.md
├── figures/
│   ├── data_distribution.png
│   ├── confusion_matrices.png
│   └── model_comparison.png
├── imdb_sentiment_analysis.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting Started

```bash
git clone https://github.com/bilalkaplan/imdb-sentiment-analysis-nlp.git
cd imdb-sentiment-analysis-nlp
pip install -r requirements.txt
# Place IMDB Dataset.csv inside data/
jupyter notebook imdb_sentiment_analysis.ipynb
```

## Author

**Bilal Kocakaplan** — Computer Engineering  
License: [MIT](LICENSE)
