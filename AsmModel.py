
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
from catboost import CatBoostClassifier

import matplotlib.pyplot as plt



df = pd.read_csv("screening_data.tsv", sep="\t")
df1 = pd.read_csv("selected_drugs_smiles.tsv", sep="\t")
df2 = pd.read_csv("selected_excipients_smiles.tsv", sep="\t")

drug_smiles = dict(zip(df1["NAME"], df1["SMILES"]))
excipient_smiles = dict(zip(df2["NAME"], df2["SMILES"]))


model_name = "seyonec/ChemBERTa-zinc-base-v1"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()



def encode_smiles(smiles):

    inputs = tokenizer(
        smiles,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    emb = outputs.last_hidden_state.mean(dim=1)

    return emb.cpu().numpy()[0]



drug_emb = {}
excipient_emb = {}

print("Encoding drugs...")
for d in tqdm(drug_smiles):
    drug_emb[d] = encode_smiles(drug_smiles[d])

print("Encoding excipients...")
for e in tqdm(excipient_smiles):
    excipient_emb[e] = encode_smiles(excipient_smiles[e])




X = []
y = []

for _, row in df.iterrows():

    d = row["DRUG"]
    e = row["EXCIPIENT"]

    emb_d = drug_emb[d]
    emb_e = excipient_emb[e]

    feature = np.concatenate([
        emb_d,
        emb_e,
        emb_d - emb_e,
        emb_d * emb_e
    ])

    X.append(feature)
    y.append(row["CLASS"])

X = np.array(X)
y = np.array(y)




models = {

    "RandomForest": RandomForestClassifier(
        n_estimators=300
    ),

    "XGBoost": xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss"
    ),

    "CatBoost": CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        verbose=False
    ),

    "MLP": MLPClassifier(
        hidden_layer_sizes=(512,256),
        max_iter=500
    )
}



for name, clf in models.items():

    print(f"\nTraining {name}")

    # 每次重新随机划分
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y
    )

    clf.fit(X_train, y_train)

    pred = clf.predict(X_test)
    prob = clf.predict_proba(X_test)[:,1]

    acc = accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, prob)

    print(f"{name} Accuracy: {acc:.4f}")
    print(f"{name} AUC: {auc:.4f}")

    fpr, tpr, _ = roc_curve(y_test, prob)

    plt.figure(figsize=(5,5))

    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0,1],[0,1],'--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {name}")

    plt.legend()

    plt.tight_layout()

    filename = f"ROC_{name}.png"
    plt.savefig(filename, dpi=300)

    plt.show()