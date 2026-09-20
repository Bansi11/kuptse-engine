import pandas as pd

def explain(data, predictions):
    for i in range(len(data)):
        line = data.iloc[i]
        verdict = predictions[i]

        protocol = line["protocol_type"]
        service = line["service"]
        duree = line["duration"]
        octets_send = line["src_bytes"]
        octets_received = line["dst_bytes"]

        if verdict == -1:
            print(f"Anomaly Connexion {protocol}/{service} - duree:{duree}, ")
            print(f"{octets_send} octets, {octets_received} octets_received")
            
        else:
            print(f"Normal Connexion {protocol}/{service} - duree:{duree}, ")