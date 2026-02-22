import joblib
from ai.featurize import compute_features
import pandas as pd 

class Classifier:
    def __init__(self, model_path="model_clf.joblib"):
        self.clf = joblib.load(model_path)

    def predict(self, smiles_list):
        feats = compute_features(smiles_list).fillna(0)
        df= pd.DataFrame(smiles_list)
        probs = self.clf.predict_proba(df)
        return dict(zip(smiles_list, probs))

if __name__ == "__main__":
    clf = Classifier()
    test = ["CCO", "c1ccccc1"]
    print(clf.predict(test))