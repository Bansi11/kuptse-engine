from ingestion.loader import load_nsl_kdd
from detection.detector import prepare_features, train_model
from reasoning.explainer import explain
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import pandas as pd

data = load_nsl_kdd("nsl_kdd_train.csv")

data_train, data_test = train_test_split(data, test_size=0.2, random_state=42)

features_train, frequences = prepare_features(data_train)
features_test = prepare_features(data_test, frequences)[0]

contamination = (data_train["label"] != "normal").mean()

model = train_model(features_train, contamination=contamination)
predictions = model.predict(features_test)

vrai_label_test = (data_test["label"].apply(lambda x: 1 if x == "normal" else -1))

correct = (predictions == vrai_label_test).sum()
total = len(vrai_label_test)
print(f"model accuracy: {correct / total}")

matrice = confusion_matrix(vrai_label_test, predictions)
tableau_matrice = pd.DataFrame(
    matrice,
    index=["Real: normal", "Real: anomaly"],
    columns=["Predicted: normal", "Predicted: anomaly"]
)

print("\nMatrice de confusion :")
print(tableau_matrice)

data_reset = data_test.reset_index(drop=True)
explain(data_reset.head(10), predictions[:10])