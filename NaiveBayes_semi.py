"""
Semi-supervised self-training with MultinomialNB.

Usage: run `python NaiveBayes_semi.py` from the workspace root.

This script:
- loads `synthetic_text_data.csv`
- holds out a test set (fully labelled)
- hides labels for a large portion of the training set to simulate unlabeled data
- trains on the small labelled pool, predicts labels for unlabeled examples with high confidence,
  adds them to the labelled pool and repeats (self-training)
- prints accuracy on the held-out test set and summary stats.
"""
#next step, try limiting the number of pseudo labels that can be added per iteration, result: no improvement, didnt think that would be the result
import random
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def self_training(df, text_col='text', label_col='category', test_size=0.2,
                  labelled_fraction=0.3, confidence_threshold=0.7, max_iter=10,
                  random_state=42, limited=False):
    rng = np.random.RandomState(random_state)

    X = df[text_col].values
    y = df[label_col].values

    # Hold out a test set (fully labelled)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)

    n_train = len(X_train_full)

    # Determine initially labelled indices (small pool) and unlabeled pool
    n_labelled = max(1, int(labelled_fraction * n_train))
    all_indices = np.arange(n_train)
    rng.shuffle(all_indices)
    #set of labelled indices
    labelled_idx = set(all_indices[:n_labelled].tolist())
    #set of unlabelled indices
    unlabeled_idx = set(all_indices[n_labelled:].tolist())

    # Fit vectorizer on all training text to avoid unseen feature issues
    vectorizer = CountVectorizer()
    #fit to all training data
    vectorizer.fit(X_train_full)

    #with help from copilot
    ##but only vectorize/transform as needed during training/prediction
    def vectorize(indices):
        texts = [X_train_full[i] for i in indices]
        return vectorizer.transform(texts)

    def get_labels(indices):
        return np.array([y_train_full[i] for i in indices])

    model = MultinomialNB()

    for iteration in range(1, max_iter + 1):
        # Train on current labelled pool
        X_lab = vectorize(sorted(labelled_idx))
        y_lab = get_labels(sorted(labelled_idx))
        model.fit(X_lab, y_lab)

        if not unlabeled_idx:
            print('No more unlabeled samples — stopping.')
            break

        # Predict probabilities on unlabeled pool
        X_unlab = vectorize(sorted(unlabeled_idx))
        #gets probs for each class for each sample
        probs = model.predict_proba(X_unlab)
        #gets prediction: class with highest prob for each sample
        preds = model.classes_[np.argmax(probs, axis=1)]
        #saves what the highest prob was for each sample
        max_probs = np.max(probs, axis=1)

        # Select high-confidence samples
        to_add_positions = np.where(max_probs >= confidence_threshold)[0]
        if len(to_add_positions) == 0:
            print(f'Iteration {iteration}: no high-confidence predictions (threshold={confidence_threshold}).')
            break
        if limited:
            frac_limit = 0.5
            n_limit = max(1, int(frac_limit * len(unlabeled_idx)))
            if len(to_add_positions) > n_limit:
                to_add_positions = rng.choice(to_add_positions, size=n_limit, replace=False)
            
        # Map back positions to original indices and add to labelled pool
        #relative positions in unlabelled array to actual index in full training set
        unlabeled_sorted_idx = sorted(unlabeled_idx)
        added_indices = [unlabeled_sorted_idx[pos] for pos in to_add_positions]
        for idx in added_indices:
            labelled_idx.add(idx)
            unlabeled_idx.remove(idx)

        print(f'Iteration {iteration}: added {len(added_indices)} samples to labelled pool; labelled pool size {len(labelled_idx)}; unlabeled left {len(unlabeled_idx)}')

    # Final evaluation on held-out test set
    X_test_vec = vectorizer.transform(X_test)
    y_test_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_test_pred)
    cm = confusion_matrix(y_test, y_test_pred, labels=model.classes_)

    print(f'Final labelled pool size: {len(labelled_idx)} (of {n_train} training samples)')
    print(f'Test accuracy: {acc:.4f}')

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title('Confusion Matrix (Semi-supervised Naive Bayes)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.show()

    return model, vectorizer


def main():
    #df = pd.read_csv('synthetic_text_data.csv')
    df = pd.read_csv('bbc-text.csv')
    # You can tweak these parameters
    model, vect = self_training(df,
                                labelled_fraction=0.5,
                                confidence_threshold=0.8,
                                max_iter=10, limited = False)


if __name__ == '__main__':
    main()
