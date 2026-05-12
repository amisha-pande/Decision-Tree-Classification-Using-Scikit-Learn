# Lab2: Classification 
# Name: Amisha Pande 
# Student Number: 0772083

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report

def main():
    # Load Boston Housing dataset
    boston = fetch_openml(name="boston", version=1, as_frame=True)

    X = boston.data
    y = boston.target.astype(float)

    # Boston dataset contains only numerical attributes
    # Discretize target into 3 classes with equal sample sizes
    y_class = pd.qcut(y, q=3, labels=[0, 1, 2])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_class, test_size=0.25, random_state=42, stratify=y_class
    )

    # Decision Tree classifier
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    # Output results
    print("Confusion Matrix (rows = true, columns = predicted):")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    main()
