# Use Python 3.10 slim image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project
COPY . .

# Install the package
RUN pip install -e .

# Create directories for models and datasets
RUN mkdir -p /app/models/checkpoints /app/models/pretrained /app/dataset/raw

# Download sample datasets
RUN python scripts/data/download_datasets.py --dataset samples

# Expose API port
EXPOSE 8000

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV EQUATION_SOLVER_MODEL="google/flan-t5-base"

# Default command runs the API server
CMD ["python", "-m", "src.api.server"]