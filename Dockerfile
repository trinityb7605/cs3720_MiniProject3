FROM python:3.14-slim-bookworm

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY server.py .

CMD ["sh", "-c", "exec python -m uvicorn server:app --host 0.0.0.0 --port \"${PORT:-10000}\""]