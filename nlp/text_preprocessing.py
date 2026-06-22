"""
Text Preprocessing for NLP
--------------------------
Common preprocessing steps used before vectorising text for classification:

    1. Lowercase
    2. Strip punctuation
    3. Tokenise (NLTK `word_tokenize`)
    4. Drop English stopwords
    5. Stem with Snowball

The notebook in this repo (`spam_classifier.ipynb`) uses these same steps
inline; this module just makes them reusable.

NLTK first-time setup:
    import nltk
    nltk.download('punkt')
    nltk.download('stopwords')
"""

import string

from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import word_tokenize


class TextPreprocessor:

    def __init__(self, language='english'):

        self.stop_words = set(stopwords.words(language))
        self.stemmer = SnowballStemmer(language)
        # `str.maketrans` lets `str.translate` strip punctuation in one pass.
        self.punctuation_table = str.maketrans('', '', string.punctuation)

    def clean(self, text):
        """Return a cleaned string: lowercased, depunctuated, destopworded, stemmed."""

        text = text.lower().translate(self.punctuation_table)
        tokens = word_tokenize(text)
        tokens = [
            self.stemmer.stem(t)
            for t in tokens
            if t not in self.stop_words and t.isalpha()
        ]
        return ' '.join(tokens)

    def clean_series(self, series):
        """Apply `clean` to every row of a pandas Series."""

        return series.astype(str).map(self.clean)
