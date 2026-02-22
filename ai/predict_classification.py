import joblib
from ai.featurize import compute_features

class Classifier:
    def __init__(self, model_path="model_clf.joblib"):
        self.clf = joblib.load(model_path)

    def predict(self, smiles_list):
        feats = compute_features(smiles_list).fillna(0)
        probs = self.clf.predict_proba(feats)[:,1]
        return dict(zip(smiles_list, probs))

if __name__ == "__main__":
    clf = Classifier()
    test = ["CCO", "c1ccccc1"]
    print(clf.predict(test))