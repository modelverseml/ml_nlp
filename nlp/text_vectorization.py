"""Text vectorisation wrappers around scikit-learn.

Two ways to turn a corpus of cleaned text into a numeric matrix:

    Count vectorisation : one column per vocabulary token, value = number
                          of occurrences in the document. Sparse integer
                          matrix.

    TF-IDF vectorisation: starts from token counts but down-weights words
                          that appear in many documents — the assumption
                          being that rare words carry more signal. Sparse
                          float matrix.

`TfidfVectorizer` is mathematically equivalent to `CountVectorizer` followed
by `TfidfTransformer`, and is what we use here for the TF-IDF path.

Both vectorisers accept the same common knobs: `max_features` to cap the
vocabulary size, `ngram_range` to include bigrams/trigrams, `min_df` /
`max_df` to ignore very rare or very common tokens.
"""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


class TextVectorizer:
    """Build either a bag-of-words or TF-IDF vectoriser with a shared interface.

    Usage:
        vec = TextVectorizer(method='tfidf', max_features=5000, ngram_range=(1, 2))
        X_train = vec.fit_transform(train_texts)
        X_test  = vec.transform(test_texts)
    """

    def __init__(self, method='tfidf', max_features=None, ngram_range=(1, 1), min_df=1, max_df=1.0):

        if method not in ('count', 'tfidf'):
            raise ValueError("method must be 'count' or 'tfidf'")

        self.method = method
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df

        # Lazily built in fit_transform — keeps the kwargs together.
        kwargs = {
            'max_features': self.max_features,
            'ngram_range': self.ngram_range,
            'min_df': self.min_df,
            'max_df': self.max_df,
        }
        self.vectorizer = (
            TfidfVectorizer(**kwargs) if method == 'tfidf' else CountVectorizer(**kwargs)
        )

    def fit_transform(self, texts):
        """Fit the vocabulary on `texts` and return the (n_docs, vocab) sparse matrix."""

        return self.vectorizer.fit_transform(texts)

    def transform(self, texts):
        """Apply the fitted vocabulary to new texts."""

        return self.vectorizer.transform(texts)

    def get_feature_names(self):
        """Return the vocabulary as a list — useful for sanity-checking."""

        return list(self.vectorizer.get_feature_names_out())
