
import argparse, json, joblib
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    with open(args.json, "r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame([data])
    model = joblib.load(args.model)
    pred = float(model.predict(df)[0])
    print(json.dumps({"prediction": pred}, indent=2))

if __name__ == '__main__':
    main()
