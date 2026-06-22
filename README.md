# ML NLP — Spam Classifier

A walkthrough of a classic NLP pipeline: take raw SMS text, clean and vectorise it, train three linear classifiers, and pick the best by F1. Covers tokenisation, stopword removal, stemming, bag-of-words / TF-IDF, three baseline classifiers, the imbalanced-class precision/recall trade-off, and a free interpretability bonus from linear coefficients.

## Repository Structure

```
NLP/
├── README.md
├── requirements.txt
├── main.py                             # runs the full walkthrough
├── nlp/                                # the package (importable)
│   ├── __init__.py
│   ├── text_preprocessing.py           # TextPreprocessor (lowercase / depunct / stopword / stem)
│   ├── text_vectorization.py           # TextVectorizer (CountVectorizer + TF-IDF wrapper)
│   ├── text_classification_models.py   # TextClassifier (Naive Bayes / LogReg / Linear SVC)
│   └── classification_metrics.py       # confusion matrix, ROC, PR, cutoff sweep
└── examples/
    └── walkthrough.py                  # end-to-end demo on a synthetic SMS corpus
```

## Getting Started

```bash
cd NLP
pip install -r requirements.txt

# First-time NLTK data download (tokeniser + stopwords)
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"

# Run the full pipeline (clean -> vectorise -> 3 classifiers -> metrics)
python main.py

# Add the diagnostic plots
python main.py --plot
```

## Dataset

To stay self-contained, [`examples/walkthrough.py`](examples/walkthrough.py) builds a small **synthetic** SMS spam/ham corpus in `make_corpus()` (~1,000 messages, ~15% spam) — no download, no network. The deliberate class imbalance keeps the precision / recall / ROC-AUC discussion below meaningful.

To run it on the real **SMS Spam Collection** instead, install `datasets` and replace `make_corpus()` with:

```python
from datasets import load_dataset
ds = load_dataset('sms_spam', split='train')   # 5,574 messages, ~13% spam
```

The rest of the pipeline (preprocess, vectorise, all three classifiers, metrics) is dataset-agnostic.

## Pipeline

| Step | Module | What it does |
|---|---|---|
| 1. Preprocess | `nlp/text_preprocessing.py` | lowercase → strip punctuation → tokenise → drop stopwords → stem |
| 2. Vectorise | `nlp/text_vectorization.py` | bag-of-words counts or TF-IDF, with optional bigrams |
| 3. Fit | `nlp/text_classification_models.py` | MultinomialNB / LogisticRegression / LinearSVC |
| 4. Evaluate | `nlp/classification_metrics.py` | accuracy / precision / recall / F1 / ROC-AUC, plus plots |

## Code Modules

Everything imports from the `nlp` package.

### Preprocessing

```python
from nlp import TextPreprocessor

pre = TextPreprocessor()
pre.clean("Win a FREE iPhone now!!! Click here.")
# 'win free iphon click'

df['clean'] = pre.clean_series(df['text'])
```

### Vectorisation

```python
from nlp import TextVectorizer

vec = TextVectorizer(method='tfidf', max_features=5000, ngram_range=(1, 2), min_df=2)
X_train = vec.fit_transform(train_texts)
X_test  = vec.transform(test_texts)
vocab   = vec.get_feature_names()
```

`method='count'` switches to bag-of-words counts. `ngram_range=(1, 2)` adds bigrams — particularly diagnostic for spam (`free entri`, `text yes`, etc.).

### Classifiers

```python
from nlp import TextClassifier

# Pick one of: 'naive_bayes', 'logistic', 'linear_svc'
clf = TextClassifier(kind='logistic').build_model(X_train, y_train)
clf.predict(X_test)
clf.predict_proba(X_test)        # P(spam) — Linear SVC uses sigmoid(decision_function)
clf.get_parameters()             # DataFrame of per-token coefficients
```

### Metrics

```python
from nlp import ClassificationMetrics

m = ClassificationMetrics(y_test, clf.predict(X_test), clf.predict_proba(X_test))
m.get_metrics()                  # accuracy / precision / recall / specificity / F1 / ROC-AUC
m.plot_confusion_matrix(labels=('ham', 'spam'))
m.plot_roc_curve()
m.plot_precision_recall_curve()
cutoff_df = m.cutoff_table()     # sweep thresholds for imbalanced data
```

## How text becomes numbers

A model can't read words, only numbers, so the first job is turning each message into a numeric vector. A few terms that show up everywhere in NLP:

- **Token** — a single unit of text, usually a word. **Tokenisation** is splitting a sentence into tokens: `"win free cash"` → `["win", "free", "cash"]`.
- **Stopwords** — extremely common words (`the`, `is`, `a`, `you`) that appear everywhere and carry almost no signal about the class, so we drop them.
- **Stemming** — chopping a word down to its root so related forms collapse into one feature: `winning`, `wins`, `winner` → `win`. Fewer, denser features and less vocabulary to learn. (Snowball is the stemmer used here.)
- **Bag-of-words** — represent a document by *which* tokens it contains and *how often*, ignoring word order. One column per vocabulary word, the value being its count in that document.
- **TF-IDF** (Term Frequency × Inverse Document Frequency) — a smarter bag-of-words. It scales each count *down* if the word appears in many documents, because a word that shows up everywhere (even after stopword removal) can't help tell classes apart. Rare, distinctive words get the most weight.
- **n-grams** — instead of single tokens, keep short sequences. A **bigram** is two adjacent tokens (`free cash`, `claim prize`). Bigrams catch phrases that single words miss, which is useful for spam.
- **Sparse matrix** — most documents use only a tiny slice of the vocabulary, so the matrix is almost all zeros. scikit-learn stores it sparsely (only the non-zeros) to save memory.

So the pipeline is: clean the text → build a vocabulary → produce one TF-IDF row per message. That matrix is what the classifiers below are trained on.

## The three classifiers

All three are **linear** models on the TF-IDF features (each token gets a weight; the score is a weighted sum of the tokens present). They differ in *how* they choose those weights.

### Naive Bayes (`MultinomialNB`)

A probabilistic model. It applies Bayes' rule and asks: *given these words, which class is more likely?*

$$P(\text{class} \mid w_1, \dots, w_n) \propto P(\text{class}) \prod_i P(w_i \mid \text{class})$$

It estimates each $P(w_i \mid \text{class})$ by simply counting how often word *i* appears in spam vs. ham during training. The "naive" part is assuming every word is independent of the others given the class — clearly false for language (words come in phrases), but it works anyway: a handful of strongly skewed words (`free`, `claim`, `prize`) push the product decisively toward the right class. It's extremely fast, needs no tuning, and is a famously strong baseline for spam.

### Logistic Regression

A linear model that learns a weight per token and squashes the weighted sum through a sigmoid to output a probability of spam. Unlike Naive Bayes it does **not** assume words are independent — it fits all the weights *together*, so it can down-weight redundant or correlated tokens. It's a touch slower to train but usually a couple of F1 points better, and its coefficients read cleanly as "how much this word pushes toward spam".

### Linear SVM (`LinearSVC`)

A Support Vector Machine looks for the decision boundary (a hyperplane) that separates spam from ham with the **widest possible margin** — the largest gap between the two classes. Only the hardest examples nearest the boundary (the "support vectors") actually determine where it sits. This margin focus makes linear SVMs excellent on high-dimensional sparse text, where they're often the best linear baseline. The one catch: a plain `LinearSVC` outputs a distance from the boundary, not a probability, so here we pass that distance through a sigmoid to get a score for ROC-AUC and ranking.

**Which to use?** Start with Naive Bayes for a fast baseline, then try Logistic Regression and Linear SVM — on the same TF-IDF features they usually edge it out by a little. The walkthrough fits all three and ranks them so you can compare on the actual data.

## Metrics that matter on imbalanced data

The dataset is ~13% spam, so a "predict ham for everything" classifier gets ~87% accuracy. Useful metrics here:

- **Recall on spam** — fraction of spam messages caught. Missing spam is the cost.
- **Precision on spam** — fraction of "spam" predictions that are actually spam. False positives annoy users.
- **F1** — harmonic mean of precision and recall.
- **ROC-AUC** — ranking quality independent of threshold; useful for cross-model comparison.
- **PR curve** — preferred over ROC when one class is rare; reads off precision at any chosen recall directly.

The `cutoff_table()` helper sweeps the probability threshold so you can pick a sensitivity/specificity point other than the default 0.5 — often a better operating point on imbalanced classes.
