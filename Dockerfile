# PII Privacy Pipeline - Docker Image
# Includes: Python app, Ollama service, Qwen 2.5 1.5b model

FROM ubuntu:22.04

# Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    OLLAMA_HOST=0.0.0.0:11434

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3-pip \
    curl \
    wget \
    ca-certificates \
    git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama
RUN curl -fsSL https://ollama.ai/install.sh | sh

# Set working directory
WORKDIR /app

# Copy app files
COPY app.py /app/
COPY urdu_privacy_pipeline.py /app/
COPY run_app.py /app/
COPY docker-entrypoint.sh /app/
COPY requirements.txt /app/

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Make entrypoint executable
RUN chmod +x /app/docker-entrypoint.sh

# Create directory for model cache (optional - helps with persistence)
RUN mkdir -p /root/.ollama

# Expose ports
# 7860: Gradio UI
# 11434: Ollama API
EXPOSE 7860 11434

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:7860/config || exit 1

# Start services
ENTRYPOINT ["/app/docker-entrypoint.sh"]
