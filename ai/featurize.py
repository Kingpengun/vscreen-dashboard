import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, Descriptors, QED
from rdkit.Chem.Pharm2D import Gobbi_Pharm2D, Generate
from tqdm import tqdm

def compute_features(smiles_list):
    rows = []
    factory = Gobbi_Pharm2D.factory
    for smi in tqdm(smiles_list, desc="Featurizing"):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append(None)
            continue

        # 2D descriptors
        descs = {
            'MolWt': Descriptors.MolWt(mol),
            'LogP': Descriptors.MolLogP(mol),
            'TPSA': Descriptors.TPSA(mol),
            'HDonors': Descriptors.NumHDonors(mol),
            'HAcceptors': Descriptors.NumHAcceptors(mol),
            'QED': QED.qed(mol),
            'NumRotatableBonds': Descriptors.NumRotatableBonds(mol),
            'FractionCSP3': Descriptors.FractionCSP3(mol),
            'NumAromaticRings': Descriptors.NumAromaticRings(mol),
            'LabuteASA': Descriptors.LabuteASA(mol)
        }
        # Morgan fingerprint
        fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=512)
        bits = np.array(fp)  # 0/1 array

        # MACCS fingerprint
        maccs_fp = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
        maccs_arr = np.zeros((maccs_fp.GetNumBits(),), dtype=int)
        for i in maccs_fp.GetOnBits():
            maccs_arr[i] = 1

        pharm_fp = Generate.Gen2DFingerprint(mol, factory)
        pharm_fp_bits = np.array(pharm_fp)

        # merge into one dict
        row = {
            **descs,
            **{f'FP_{i}': bits[i] for i in range(len(bits))},
            **{f'MACCS_{i}': int(maccs_arr[i]) for i in range(len(maccs_arr))},
        }
        rows.append(row)

    df = pd.DataFrame(rows, index=smiles_list)
    return df