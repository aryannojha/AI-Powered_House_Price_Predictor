
.PHONY: train api ui test

train:
	python -m src.house_price.train --data src/data/houses.csv --out artifacts/model.joblib

api:
	uvicorn src.house_price.api:app --reload --port 8000

ui:
	streamlit run src/house_price/app_streamlit.py

test:
	pytest -q
