import pandas as pd
from sklearn.ensemble import IsolationForest


def encode_by_frequency(column, frequency_ref=None):
    if frequency_ref is not None:
        frequences = frequency_ref
    else:
        frequences = column.value_counts(normalize=True)
    return column.map(frequences), frequences

def prepare_features(data, frequency_ref=None):
    if frequency_ref is None:
        frequency_ref = {}


    protocol_encoded, frequency_ref["protocol_type"] = encode_by_frequency(data["protocol_type"], frequency_ref.get("protocol_type"))
    service_encoded, frequency_ref["service"] = encode_by_frequency(data["service"], frequency_ref.get("service"))
    flag_encoded, frequency_ref["flag"] = encode_by_frequency(data["flag"], frequency_ref.get("flag"))

    categorised_encoded = pd.DataFrame({
        "protocol_type_frequency": protocol_encoded,
        "service_frequency": service_encoded,
        "flag_frequency": flag_encoded
    })

    numeriques = data.select_dtypes(include="number")
    features = pd.concat([categorised_encoded, numeriques], axis=1)

    frequences_used = {
        protocol_encoded.name: frequency_ref["protocol_type"],
        service_encoded.name: frequency_ref["service"],
        flag_encoded.name: frequency_ref["flag"]
    }
    return features, frequences_used

def train_model(features, contamination=0.1):
    model = IsolationForest(contamination=contamination, random_state=42)
    model.fit(features)
    return model