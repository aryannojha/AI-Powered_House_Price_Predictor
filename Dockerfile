
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p artifacts && python -m src.house_price.train --data src/data/houses.csv --out artifacts/model.joblib || true

EXPOSE 8000
CMD ["uvicorn", "src.house_price.api:app", "--host", "0.0.0.0", "--port", "8000"]
