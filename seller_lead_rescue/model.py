from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURES = [
    "Car Brand",
    "Car Age (years)",
    "Estimated Value (INR)",
    "Valuation Completed",
    "Inspection Scheduled",
    "Inspection Completed",
    "Days Since Last Interaction",
    "Follow-ups",
]
NUMERIC_FEATURES = [feature for feature in FEATURES if feature != "Car Brand"]
CATEGORICAL_FEATURES = ["Car Brand"]


@dataclass
class LeadModel:
    pipeline: Pipeline
    metrics: dict[str, float]
    active_leads: pd.DataFrame


def train_and_score(leads: pd.DataFrame) -> LeadModel:
    """Train only on closed leads and only on signals available before the outcome."""
    closed = leads[leads["Lead Status"] != "Active"].copy()
    active = leads[leads["Lead Status"] == "Active"].copy()
    X = closed[FEATURES].copy()
    y = (closed["Lead Status"] == "Dropped").astype(int)

    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("brand", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = pipeline.predict(X_test)
    metrics = {
        "ROC-AUC": float(roc_auc_score(y_test, probabilities)),
        "Precision": float(precision_score(y_test, predictions, zero_division=0)),
        "Recall": float(recall_score(y_test, predictions, zero_division=0)),
        "Accuracy": float(accuracy_score(y_test, predictions)),
    }

    pipeline.fit(X, y)
    active["Drop-off Probability"] = pipeline.predict_proba(active[FEATURES])[:, 1]
    return LeadModel(pipeline=pipeline, metrics=metrics, active_leads=active)
