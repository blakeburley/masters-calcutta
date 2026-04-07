# ── Masters Calcutta 2026 — Railway Deployment ────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Install dependencies (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy Streamlit config first (disables file watcher, sets server options)
COPY .streamlit/ /root/.streamlit/

# Copy application code and data
COPY src/ ./src/
COPY data/ ./data/

# Railway injects $PORT at runtime; default 8501 for local runs
ENV PORT=8501

EXPOSE 8501

# Use sh -c so $PORT is shell-expanded at container start
CMD ["sh", "-c", "streamlit run src/app.py --server.port $PORT"]
