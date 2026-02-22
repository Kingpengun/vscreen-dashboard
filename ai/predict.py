import joblib
from ai.featurize import compute_features
import pandas as pd

class Classifier:
    def __init__(self, model_path="ash.dmp"):
        self.clf = joblib.load(model_path)

    def predict(self, smiles_list):
        feats = compute_features(smiles_list).fillna(0)
        probs = self.clf.predict_proba(feats)[:,1]
        return dict(zip(smiles_list, probs))

if __name__ == "__main__":
    clf = Classifier()
    test = ["CN(CC1=CN=C2C(=N1)C(=NC(=N2)N)N)C3=CC=C(C=C3)C(=O)N[C@@H](CCC(=O)O)C(=O)O", "C[C@@H]1[C@H](OC=C2C1=C(C(=C(C2=O)C(=O)O)O)C)C"]
    print(clf.predict(test))