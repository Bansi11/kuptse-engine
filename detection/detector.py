import pandas as pd
from sklearn.ensemble import IsolationForest

def detect_anomalies(data, contamination=0.1):
    categorielles = pd.get_dummies(data[["protocol_type", "services", "flag"]])
    numeriques = data.select_dtypes(include="number")
    features = pd.concat([categorielles, numeriques], axis=1)
    model = IsolationForest(contamination=contamination, random_state=42)
    model.fit(features)
    predictions = model.predict(features)
    return predictions