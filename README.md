# ML NLP — Spam Classifier

A walkthrough of a classic NLP pipeline: take raw SMS text, clean and vectorise it, train three linear classifiers, and pick the best by F1. Covers tokenisation, stopword removal, stemming, bag-of-words / TF-IDF, three baseline classifiers, the imbalanced-class precision/recall trade-off, and a free interpretability bonus from linear coefficients.

## Repository Structure

```
ml_nlp/
├── README.md
├── requirements.txt
├── spam_classifier.ipynb           # End-to-end walkthrough (10 sections)
├── text_preprocessing.py           # TextPreprocessor (lowercase / depunct / stopword / stem)
├── text_vectorization.py           # TextVectorizer (CountVectorizer + TF-IDF wrapper)
├── text_classification_models.py   # TextClassifier (Naive Bayes / LogReg / Linear SVC)
└── classification_metrics.py       # Confusion matrix, ROC, PR, cutoff sweep
```

## Getting Started

```bash
cd ml_nlp
pip install -r requirements.txt

# First-time NLTK data download
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"

jupyter notebook spam_classifier.ipynb
```

## Dataset

The notebook pulls the **SMS Spam Collection** dataset at runtime via Hugging Face Datasets — no file is checked into the repo:

```python
from datasets import load_dataset
ds = load_dataset('sms_spam', split='train')
```

5,574 SMS messages labelled `ham` (legitimate) or `spam`. Class distribution is naturally imbalanced (~13% spam), which is realistic for filtering.

## Pipeline

| Step | Module | What it does |
|---|---|---|
| 1. Preprocess | `text_preprocessing.py` | lowercase → strip punctuation → tokenise → drop stopwords → stem |
| 2. Vectorise | `text_vectorization.py` | bag-of-words counts or TF-IDF, with optional bigrams |
| 3. Fit | `text_classification_models.py` | MultinomialNB / LogisticRegression / LinearSVC |
| 4. Evaluate | `classification_metrics.py` | accuracy / precision / recall / F1 / ROC-AUC, plus plots |

## Code Modules

### Preprocessing

```python
from text_preprocessing import TextPreprocessor

pre = TextPreprocessor()
pre.clean("Win a FREE iPhone now!!! Click here.")
# 'win free iphon click'

df['clean'] = pre.clean_series(df['text'])
```

### Vectorisation

```python
from text_vectorization import TextVectorizer

vec = TextVectorizer(method='tfidf', max_features=5000, ngram_range=(1, 2), min_df=2)
X_train = vec.fit_transform(train_texts)
X_test  = vec.transform(test_texts)
vocab   = vec.get_feature_names()
```

`method='count'` switches to bag-of-words counts. `ngram_range=(1, 2)` adds bigrams — particularly diagnostic for spam (`free entri`, `text yes`, etc.).

### Classifiers

```python
from text_classification_models import TextClassifier

# Pick one of: 'naive_bayes', 'logistic', 'linear_svc'
clf = TextClassifier(kind='logistic').build_model(X_train, y_train)
clf.predict(X_test)
clf.predict_proba(X_test)        # P(spam) — Linear SVC uses sigmoid(decision_function)
clf.get_parameters()             # DataFrame of per-token coefficients
```

### Metrics

```python
from classification_metrics import ClassificationMetrics

m = ClassificationMetrics(y_test, clf.predict(X_test), clf.predict_proba(X_test))
m.get_metrics()                  # accuracy / precision / recall / specificity / F1 / ROC-AUC
m.plot_confusion_matrix(labels=('ham', 'spam'))
m.plot_roc_curve()
m.plot_precision_recall_curve()
cutoff_df = m.cutoff_table()     # sweep thresholds for imbalanced data
```

## Why Naive Bayes for spam

For a text classification task with binary labels, Naive Bayes models

$$P(\text{class} \mid w_1, w_2, \dots, w_n) \propto P(\text{class}) \prod_i P(w_i \mid \text{class})$$

The independence assumption (each word is independent of the others given the class) is clearly wrong for natural language — words come in phrases and depend on context. But the multiplied likelihoods still concentrate probability mass on the right class whenever there are a few highly discriminative tokens (`FREE`, `win`, `prize`, `claim`, …). It's fast to train, has no hyperparameters worth tuning, and gives a strong baseline.

In practice, **Logistic Regression** and **Linear SVC** on the same TF-IDF features usually edge out Naive Bayes on F1 by a couple of points. The notebook fits all three so you can compare on the actual data.

## Metrics that matter on imbalanced data

The dataset is ~13% spam, so a "predict ham for everything" classifier gets ~87% accuracy. Useful metrics here:

- **Recall on spam** — fraction of spam messages caught. Missing spam is the cost.
- **Precision on spam** — fraction of "spam" predictions that are actually spam. False positives annoy users.
- **F1** — harmonic mean of precision and recall.
- **ROC-AUC** — ranking quality independent of threshold; useful for cross-model comparison.
- **PR curve** — preferred over ROC when one class is rare; reads off precision at any chosen recall directly.

The notebook's `cutoff_table()` sweeps the probability threshold so you can pick a sensitivity/specificity point other than the default 0.5 — often a better operating point on imbalanced classes.
