FROM python:3.14-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-api.txt ./
RUN python -m pip install --no-cache-dir -r requirements-api.txt
COPY main.py train_model.py model.pkl ./
COPY model_6month.pkl ./
COPY model_metadata.json ./
COPY model_6month_metadata.json ./
COPY demo_profiles.sqlite3 ./
COPY six_month_records.sqlite3 ./
COPY frontend ./frontend
COPY docs ./docs
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
