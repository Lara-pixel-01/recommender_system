FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY artifacts/data.pkl artifacts/lae_models.npz artifacts/
ENV PYTHONPATH=/app/src RECSYS_ARTIFACTS=/app/artifacts
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "recsys.serving.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
