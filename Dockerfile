# Not required by the assessment (production deployment is explicitly out of
# scope), but included since it makes free-tier hosting (Render, Railway,
# Fly.io) close to a one-click deploy for the live-URL requirement.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
