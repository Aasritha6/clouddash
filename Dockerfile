# Not required by the assessment (production deployment is explicitly out of
# scope), but included since it makes free-tier hosting (Render, Railway,
# Fly.io) close to a one-click deploy for the live-URL requirement.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PORT=8000
# Expose port 7860 for Hugging Face's UI routing
EXPOSE 7860

# Run FastAPI on 8000 in the background (&) AND Streamlit on 7860 in the foreground
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} & streamlit run app.py --server.port 7860 --server.address 0.0.0.0"]
