from ingestion.loader import load_nsl_kdd
from detection.detector import detect_anomalies

data = load_nsl_kdd("nsl_kdd_train.csv")
   print(data.columns.tolist())

vrai_label = data["label"].apply(lambda x: 1 if x == "normal" else -1)
proportion_anomalies = (vrai_label == -1).mean()
print(f"Proportion réelle d'anomalies : {proportion_anomalies:.2f}")

predictions = detect_anomalies(data, contamination=proportion_anomalies)

correct = (predictions == vrai_label).sum()
total = len(vrai_label)
print(f"Le modèle a correctement classé {correct} lignes sur {total}.")

from sklearn.metrics import classification_report, confusion_matrix

import pandas as pd
matrice = confusion_matrix(vrai_label, predictions, labels=[1, -1])
tableau_matrice = pd.DataFrame(
    matrice,
    index=["Reel : normal", "Reel : anomalie"],
    columns=["Predit : normal", "predit : anomalie"]
)

print("\nMatrice de confusion :")
print(tableau_matrice)
