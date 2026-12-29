"""Illustrative walkthrough placeholder; verify against the exact Sheet 3 material."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier

def main():
    # Supplied inputs for this self-contained example (small labelled toy dataset).
    X = np.array([[1, 1], [1, 2], [2, 1], [7, 7], [8, 7], [7, 8]])
    y = np.array([0, 0, 0, 1, 1, 1])
    model = DecisionTreeClassifier(max_depth=2, random_state=42)
    model.fit(X, y)
    sample = np.array([[1.5, 1.5], [7.5, 7.5]])
    predictions = model.predict(sample)
    print("Walkthrough sample inputs:")
    print("X =", X.tolist())
    print("y =", y.tolist())
    print("Test inputs =", sample.tolist())
    print("Predictions =", predictions.tolist())

if __name__ == "__main__":
    main()
