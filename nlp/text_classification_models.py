"""Text-classification model wrappers.

Three reasonable baselines for vectorised text:

    MultinomialNB  : Naive Bayes for count features. Very fast, no
                     hyperparameters worth tuning, surprisingly strong
                     baseline for spam-style text.

    LogisticRegression: linear model with L2 regularisation by default. A
                     touch slower to train but usually a few points more
                     accurate than NB on harder problems.

    LinearSVC      : linear SVM with hinge loss. Often the best linear
                     baseline on high-dimensional sparse data; does not
                     expose `predict_proba` natively (calibration is
                     optional).

Each wrapper exposes the same `build_model / predict / predict_proba /
get_parameters` interface so they can be swapped in the notebook.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


class TextClassifier:
    """Fit a text classifier of the chosen kind on (X, y).

    `X` is expected to be the sparse matrix returned by a text vectoriser
    (`CountVectorizer` or `TfidfVectorizer`); `y` is a label array.
    """

    def __init__(self, kind='naive_bayes', **kwargs):

        if kind not in ('naive_bayes', 'logistic', 'linear_svc'):
            raise ValueError("kind must be 'naive_bayes', 'logistic', or 'linear_svc'")

        self.kind = kind
        self.kwargs = kwargs
        self.model = None

    def build_model(self, X, y):
        """Fit and store the classifier; return it as well for chaining."""

        if self.kind == 'naive_bayes':
            self.model = MultinomialNB(**self.kwargs)
        elif self.kind == 'logistic':
            # `max_iter` bumped from the sklearn default so LBFGS doesn't warn
            # on high-dimensional sparse text features.
            self.kwargs.setdefault('max_iter', 1000)
            self.model = LogisticRegression(**self.kwargs)
        else:
            self.model = LinearSVC(**self.kwargs)

        self.model.fit(X, y)
        return self.model

    def predict(self, X):

        return self.model.predict(X)

    def predict_proba(self, X):
        """Return P(class=1 | X). LinearSVC has no native predict_proba — use
        the signed distance to the hyperplane as a calibrated-enough score."""

        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)[:, 1]
        # LinearSVC: convert the decision function (signed distance) into a
        # monotone score in [0, 1] using the sigmoid. Not properly calibrated
        # but fine for ranking / ROC-AUC.
        from scipy.special import expit
        return expit(self.model.decision_function(X))

    def get_parameters(self):
        """Return a DataFrame of (feature, coefficient) pairs.

        Only meaningful for linear models; for NB we report the log-prob
        difference between class 1 and class 0 for each feature.
        """

        if self.kind == 'naive_bayes':
            # feature_log_prob_ shape: (n_classes, n_features)
            log_ratio = self.model.feature_log_prob_[1] - self.model.feature_log_prob_[0]
            return pd.DataFrame({'coefficient': log_ratio})

        coef = self.model.coef_
        # Both LogReg and LinearSVC store coef as (1, n_features) for binary.
        return pd.DataFrame({'coefficient': coef[0]})
