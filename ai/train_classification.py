import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_auc_score, classification_report
from ai.featurize import compute_features

def load_data(path="data/MolActivity.csv"):
    df = pd.read_csv(path).dropna(subset=['smiles','activity'])
    # Map string labels to integers:
    label_map = {
        "Active": 1,
        "Inactive": 0,
        "active": 1,
        "inactive": 0,
    }
    df['activity'] = df['activity'].map(label_map)
    df['activity'] = df['activity'].astype(int)
    return df

def train(out_model="model_xgb.joblib"):
    # 1) load
    df = load_data()
    smiles = df['smiles'].tolist()
    y = df['activity'].values

    # 2) featurize
    X = compute_features(smiles).fillna(0)

    # 3) split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4) grid + fit
    base = XGBClassifier(eval_metric='logloss', random_state=42, tree_method='hist', scale_pos_weight=13.7)
    grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 6, 10],
        'learning_rate': [0.01, 0.1]
    }
    clf = GridSearchCV(base, grid, cv=4, scoring='roc_auc', n_jobs=-1)
    clf.fit(X_train, y_train)

    # 5) evaluate
    y_proba = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print(f"Test ROC AUC: {auc:.3f}")
    print(classification_report(y_test, clf.predict(X_test)))

    # 6) save best model
    joblib.dump(clf.best_estimator_, out_model)
    print(f"Saved model to {out_model}")
    joblib.dump(clf, "ash.dmp")
    print(f"Saved model to Ash.dmp ")

    # Get the best estimator from the grid search
    best_model = clf.best_estimator_

    # Get feature importances
    importances = best_model.feature_importances_
    feature_names = X_train.columns

    # Create a DataFrame for easy viewing
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)

    # Print the top 20 most important features
    print("\nTop 20 Most Important Features:")
    print(importance_df.head(20))
    
if __name__ == "__main__":
    train()