"""NLP text-classification toolkit.

The pieces of a classic text-classification pipeline, each reusable on its own:

    TextPreprocessor    : clean raw text (lowercase, depunctuate, tokenise,
                          drop stopwords, stem)
    TextVectorizer      : turn cleaned text into a numeric matrix
                          (bag-of-words counts or TF-IDF)
    TextClassifier      : fit a baseline classifier (Naive Bayes / Logistic
                          Regression / Linear SVC)
    ClassificationMetrics: accuracy / precision / recall / F1 / ROC-AUC + plots

See README.md for the theory and examples/walkthrough.py for a runnable demo
(a self-contained synthetic SMS spam corpus).
"""

from .classification_metrics import ClassificationMetrics
from .text_classification_models import TextClassifier
from .text_preprocessing import TextPreprocessor
from .text_vectorization import TextVectorizer

__all__ = [
    "TextPreprocessor",
    "TextVectorizer",
    "TextClassifier",
    "ClassificationMetrics",
]

__version__ = "1.0.0"
