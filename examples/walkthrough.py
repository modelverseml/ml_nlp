"""End-to-end spam-classifier walkthrough.

Replaces the old notebook with a runnable script. To stay self-contained it
builds a small synthetic SMS spam/ham corpus instead of downloading a dataset,
then runs the real NLP pipeline on it:

    1. generate an imbalanced synthetic corpus (~15% spam)
    2. clean the text   (TextPreprocessor: lowercase / depunct / stopword / stem)
    3. vectorise it     (TextVectorizer: TF-IDF with bigrams)
    4. fit three baselines and compare them (Naive Bayes / Logistic / Linear SVC)
    5. show the tokens the best model leans on, and classify a few demo messages

Run from the repository root:

    python examples/walkthrough.py            # print the full walkthrough
    python examples/walkthrough.py --plot     # also show confusion / ROC / PR plots
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from _helpers import add_repo_root_to_path

add_repo_root_to_path()

from nlp import (  # noqa: E402  (import after the sys.path tweak)
    ClassificationMetrics,
    TextClassifier,
    TextPreprocessor,
    TextVectorizer,
)

RANDOM_STATE = 42


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def make_corpus(rng):
    """Build a small, imbalanced synthetic SMS corpus (label 1 = spam)."""
    ham_templates = [
        "hey are we still meeting for {meal} later",
        "can you call me when you get home please",
        "i'll be there in {n} minutes see you soon",
        "thanks for the lift earlier really appreciated it",
        "did you finish the {thing} assignment yet",
        "running late sorry stuck in traffic right now",
        "happy birthday hope you have a lovely day",
        "let me know what time works for you tomorrow",
        "i left my charger at your place can you grab it",
        "good morning don't forget the meeting at {n}",
    ]
    spam_templates = [
        "congratulations you have won a free {prize} claim now",
        "urgent your account has been suspended click this link",
        "free entry to win {prize} text yes to claim your prize",
        "you have been selected for a cash reward call now to claim",
        "limited offer get {prize} for free click here today only",
        "winner you have won {n} dollars reply now to collect cash",
        "act now exclusive deal claim your free gift before it expires",
        "your number won our weekly prize draw call to claim cash now",
    ]
    meals = ["lunch", "dinner", "coffee", "breakfast"]
    things = ["math", "history", "physics", "english"]
    prizes = ["iphone", "voucher", "holiday", "laptop", "gift card"]

    rows = []
    for _ in range(850):  # ham
        t = rng.choice(ham_templates)
        rows.append((t.format(meal=rng.choice(meals), thing=rng.choice(things),
                              n=rng.integers(2, 9)), 0))
    for _ in range(150):  # spam (~15%)
        t = rng.choice(spam_templates)
        rows.append((t.format(prize=rng.choice(prizes), n=rng.integers(500, 9000)), 1))

    df = pd.DataFrame(rows, columns=["text", "label"]).sample(
        frac=1, random_state=RANDOM_STATE
    ).reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser(description="Run the spam-classifier walkthrough.")
    parser.add_argument("--plot", action="store_true", help="show confusion / ROC / PR plots")
    args = parser.parse_args()

    rng = np.random.default_rng(RANDOM_STATE)

    section("Dataset (synthetic SMS spam corpus)")
    df = make_corpus(rng)
    print(f"Messages: {len(df)}, spam rate = {df['label'].mean():.3f}")

    train_texts, test_texts, y_train, y_test = train_test_split(
        df["text"], df["label"], train_size=0.7, stratify=df["label"],
        random_state=RANDOM_STATE,
    )

    section("Preprocess + vectorise (TF-IDF with bigrams)")
    pre = TextPreprocessor()
    train_clean = pre.clean_series(train_texts)
    test_clean = pre.clean_series(test_texts)
    print(f'Example: "{train_texts.iloc[0]}"')
    print(f'Cleaned: "{train_clean.iloc[0]}"')

    vec = TextVectorizer(method="tfidf", max_features=5000, ngram_range=(1, 2), min_df=2)
    X_train = vec.fit_transform(train_clean)
    X_test = vec.transform(test_clean)
    print(f"Vocabulary size: {len(vec.get_feature_names())}")

    section("Compare three classifiers")
    classifiers = {
        "Multinomial NB": TextClassifier(kind="naive_bayes"),
        "Logistic Regression": TextClassifier(kind="logistic"),
        "Linear SVC": TextClassifier(kind="linear_svc"),
    }
    rows = []
    fitted = {}
    for name, clf in classifiers.items():
        clf.build_model(X_train, y_train)
        fitted[name] = clf
        m = ClassificationMetrics(y_test, clf.predict(X_test), clf.predict_proba(X_test))
        from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
        rows.append({
            "model": name,
            "precision": round(precision_score(y_test, clf.predict(X_test), zero_division=0), 4),
            "recall": round(recall_score(y_test, clf.predict(X_test), zero_division=0), 4),
            "f1": round(f1_score(y_test, clf.predict(X_test), zero_division=0), 4),
            "roc_auc": round(roc_auc_score(y_test, clf.predict_proba(X_test)), 4),
        })
    table = pd.DataFrame(rows).sort_values("f1", ascending=False)
    print(table.to_string(index=False))

    best_name = table.iloc[0]["model"]
    best = fitted[best_name]
    section(f"Top spam-indicating tokens ({best_name})")
    params = best.get_parameters()
    params["token"] = vec.get_feature_names()
    top = params.sort_values("coefficient", ascending=False).head(10)
    print(top[["token", "coefficient"]].to_string(index=False))

    section("Classify a few new messages")
    examples = [
        "hey are we still on for coffee tomorrow",
        "FREE entry win a brand new iphone click now to claim",
        "can you send me the notes from class",
        "urgent claim your cash prize before it expires",
    ]
    X_demo = vec.transform(pre.clean_series(pd.Series(examples)))
    preds = best.predict(X_demo)
    for text, pred in zip(examples, preds):
        print(f"  [{'SPAM' if pred == 1 else 'ham '}]  {text}")

    if args.plot:
        section("Diagnostic plots (best model)")
        m = ClassificationMetrics(y_test, best.predict(X_test), best.predict_proba(X_test))
        m.plot_confusion_matrix(labels=("ham", "spam"))
        m.plot_roc_curve()
        m.plot_precision_recall_curve()

    print()


if __name__ == "__main__":
    main()
