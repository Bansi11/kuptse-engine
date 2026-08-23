import pandas as pd

def explain(data, predictions):
    for i in range(len(data)):
        port = data.loc[i, "port"]
        duration = data.loc[i, "duration"]
        verdict = predictions[i]

        if verdict == -1:
            print(f"anomaly detected - port: {port}, duration: {duration} seconds.")
        else:
            print(f"normal - port: {port}, duration: {duration} seconds.")