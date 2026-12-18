# IMDB Movie Review Sentiment Analysis (TF-IDF vs. Word2Vec)

This repository contains a sentiment classification project on the IMDB 50K Movie Reviews dataset. The goal is to compare two different text representation methods (TF-IDF and Word2Vec Average Word Vectors) across four machine learning classifiers: Decision Tree, Random Forest, Naive Bayes, and K-Nearest Neighbors.

I built this project as part of my Natural Language Processing coursework in Computer Engineering and organized the full notebook, figures, and experiments here.

## Dataset and Sampling

The original dataset comes from Kaggle ([IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)) and contains 50,000 English movie reviews split evenly between `positive` (25,000) and `negative` (25,000) labels, with no missing values.

Working with all 50,000 rows locally makes KNN distance calculations and Random Forest training slow and memory-heavy, so I took a stratified sample of 20,000 reviews (10,000 positive, 10,000 negative) and split it 80/20 with stratification (`random_state=42`):

- Original dataset: 50,000 reviews (25,000 positive / 25,000 negative)
- Stratified sample: 20,000 reviews (10,000 positive / 10,000 negative)
- Training set (80%): 16,000 reviews (8,000 positive / 8,000 negative)
- Test set (20%): 4,000 reviews (2,000 positive / 2,000 negative)

Labels are mapped to `1` for positive and `0` for negative.

![Dataset Distribution](figures/data_distribution.png)

## Text Preprocessing

Raw IMDB reviews contain HTML line breaks (`<br />`), contractions, release years, punctuation, and informal spelling. Before vectorization, every review goes through the same cleaning function (`preprocess_text` in the notebook):

1. Remove HTML tags (`<[^>]+>`) and any URLs or email addresses.
2. Expand English contractions using the `contractions` library (for example, `don't` becomes `do not`, `can't` becomes `cannot`).
3. Lowercase the entire review.
4. Remove date expressions (numeric formats like `12/05/2020`, written dates like `January 15, 2020`, and decades like `1990s` or `'80s`), standalone numbers, and all punctuation/non-letter characters.
5. Tokenize and drop standard English stopwords from NLTK, while explicitly keeping negation words (`not`, `no`, `never`, `nor`, `neither`). Dropping `not` turns phrases like `"not good"` into `"good"`, which hurts sentiment classification.
6. Filter single-character tokens and apply `WordNetLemmatizer`.

Preprocessing all 20,000 reviews takes about 13.4 seconds on CPU.

## Feature Extraction

To avoid data leakage from the test set into the vocabulary or embedding space, both feature extractors are fitted only on the 16,000 training reviews and then used to transform the 4,000 test reviews.

### 1. TF-IDF

Configured via `TfidfVectorizer` with:
- `max_features=5000`
- `ngram_range=(1, 2)` so negation bigrams like `absolutely no` and `not good` are captured alongside single words
- `min_df=5`, `max_df=0.90` to cut out rare typos and corpus-wide filler words
- `sublinear_tf=True` (`1 + log(tf)`) so repeated words in long reviews do not dominate the score

This produces a `(16000, 5000)` training matrix and `(4000, 5000)` test matrix with `98.28%` sparsity (fit + transform time: `6.90 s`).

### 2. Word2Vec + Average Word Vectors (AWV)

A Skip-Gram Word2Vec model (`gensim`) is trained on the tokenized training reviews with:
- `vector_size=100`, `window=5`, `min_count=3`, `sg=1`, `epochs=10`, `seed=42`

The resulting vocabulary has 27,531 unique tokens. As a quick check on the learned embedding space, the closest neighbors to `excellent` are `superb (0.818)`, `terrific (0.796)`, `wonderful (0.762)`, `great (0.754)`, and `marvelous (0.737)`; for `awful`, they are `terrible (0.804)`, `horrible (0.753)`, `atrocious (0.733)`, `existant (0.718)` (a common misspelling in negative reviews like "non-existant plot"), and `dreadful (0.714)`.

Because Word2Vec outputs one vector per word, each review is turned into a single 100-dimensional vector by averaging the embeddings of all in-vocabulary words in that review (out-of-vocabulary words are skipped). This gives a dense `(16000, 100)` training matrix and `(4000, 100)` test matrix (`31.17 s` total).

## Models and Implementation Notes

Four classifiers were trained on both representations (8 models total):

- `DecisionTreeClassifier(random_state=42)`
- `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)`
- `Naive Bayes`: TF-IDF uses `MultinomialNB()`, which is standard for non-negative term weights. Word2Vec average vectors contain negative floating-point values, which `MultinomialNB` does not accept, so Word2Vec uses `GaussianNB()` instead.
- `KNeighborsClassifier(n_neighbors=5, n_jobs=-1)`

## Results (Test Set, N = 4,000)

| Model | TF-IDF Macro F1 | TF-IDF Accuracy | Word2Vec Macro F1 | Word2Vec Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Decision Tree | 0.7075 | 0.7075 | 0.7222 | 0.7222 |
| Random Forest | 0.8422 | 0.8423 | 0.8382 | 0.8383 |
| Naive Bayes | **0.8610** | **0.8610** | 0.7732 | 0.7738 |
| K-Nearest Neighbors | 0.7728 | 0.7735 | 0.7946 | 0.7950 |

![Confusion Matrices](figures/confusion_matrices.png)

![Model Performance Comparison](figures/model_comparison.png)

## Discussion of Findings

1. **TF-IDF + Multinomial Naive Bayes finished first overall (`86.10%` accuracy, `0.8610` Macro F1).** It made 556 errors out of 4,000 test reviews (296 false positives and 260 false negatives) and trained in `0.01 s`. Sentiment in movie reviews depends heavily on specific adjectives and short phrases, and TF-IDF with bigrams gives those terms direct weight.
2. **Random Forest was the most reliable classifier across both representations.** It scored `84.23%` on TF-IDF (316 false positives, 315 false negatives) and `83.83%` on Word2Vec (346 false positives, 301 false negatives), beating every other model on Word2Vec. Compared to a single Decision Tree (`70.75%` on TF-IDF, `72.22%` on Word2Vec), bagging 200 trees reduced overfitting by roughly 12–13.5 percentage points.
3. **Why TF-IDF slightly beat Word2Vec on average (`79.61%` vs. `78.23%` mean accuracy):** Averaging all word vectors in a review treats every word equally. In a 200-word movie review that spends three paragraphs summarizing the plot and one sentence saying the ending was terrible, plain averaging washes out the sentiment words. TF-IDF avoids this by down-weighting common plot words across documents.
4. **Why KNN and Decision Tree improved on Word2Vec:** KNN jumped from `77.35%` to `79.50%` (+2.15 points) and Decision Tree went from `70.75%` to `72.22%` (+1.47 points) when moving from TF-IDF to Word2Vec. Euclidean distance in a 5,000-dimensional matrix that is 98.28% zeros is noisy; compressing reviews into 100 dense semantic dimensions makes nearest-neighbor search and tree splits work better.
5. **Why Naive Bayes dropped sharply on Word2Vec (`86.10%` -> `77.38%`):** `GaussianNB` assumes each of the 100 embedding dimensions is independent and normally distributed, which does not match how Word2Vec coordinates behave.

## Limitations and Next Steps

- Simple vector averaging ignores word order and gives equal weight to neutral and opinionated words. Weighting each Word2Vec token vector by its TF-IDF score before averaging usually improves dense representations.
- Linear models like Logistic Regression or Linear SVM on TF-IDF features typically perform even better than Naive Bayes on IMDB reviews, and fine-tuning a pretrained transformer (such as DistilBERT) would handle sarcasm and long-range negation much better than bag-of-words or static embeddings.

## Repository Structure

```text
imdb-sentiment-analysis-nlp/
├── data/
│   └── README.md               # Kaggle download instructions (CSV is gitignored)
├── figures/
│   ├── data_distribution.png
│   ├── confusion_matrices.png
│   └── model_comparison.png
├── imdb_sentiment_analysis.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

## Running Locally

Because `IMDB Dataset.csv` is ~66 MB, it is excluded via `.gitignore`. Download it from Kaggle and save it as `data/IMDB Dataset.csv`, then run:

```bash
git clone https://github.com/bilalkaplan/imdb-sentiment-analysis-nlp.git
cd imdb-sentiment-analysis-nlp
pip install -r requirements.txt
jupyter notebook imdb_sentiment_analysis.ipynb
```

Required NLTK corpora (`stopwords`, `punkt`, `wordnet`, `omw-1.4`) are downloaded automatically in the first code cell.

## Author

Bilal Kocakaplan — Computer Engineering  
MIT License ([LICENSE](LICENSE))
