# ── Masters Calcutta 2026 — Railway Deployment ────────────────────────────────
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install dependencies first (layer-cached separately from app code)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and data
COPY src/ ./src/
COPY data/ ./data/

# Streamlit config: disable telemetry, set default theme
RUN mkdir -p /root/.streamlit && printf "\
[general]\n\
email = \"\"\n\
[server]\n\
headless = true\n\
enableCORS = false\n\
" > /root/.streamlit/credentials.toml

# Railway injects $PORT at runtime
ENV PORT=8501

EXPOSE 8501

CMD streamlit run src/app.py \
    --server.port $PORT \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false
