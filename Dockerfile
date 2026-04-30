# Dockerfile - PetEVAL Veterinary NLP Demo
# Build last — after all models are trained and demo/app.py is verified locally.
#
# Build:   docker build -t peteval-nlp .
# Run:     docker run -p 7860:7860 -e HF_TOKEN=your_token peteval-nlp
# Open:    http://localhost:7860

# Use an official Python slim image to keep the container small
FROM python:3.10-slim

# Set working directory inside the container
WORKDIR /app

# Install system dependencies
# libgomp1 is required by some torch builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker layer caching
# If only app code changes, the pip install layer is not rebuilt
COPY requirements.txt .

# Install Python dependencies
# no-cache-dir keeps the image smaller
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files into the container
COPY demo/       ./demo/
COPY data/mlb.pkl        ./data/mlb.pkl
COPY data/class_weights.pkl ./data/class_weights.pkl
COPY models/petbert_checkpoint/ ./models/petbert_checkpoint/

# Environment variables
# HF_TOKEN must be passed at runtime — never bake tokens into the image
ENV MODEL_DIR=/app/models/petbert_checkpoint
ENV MLB_PATH=/app/data/mlb.pkl

# Expose the Gradio default port
EXPOSE 7860

# Run the Gradio app
CMD ["python", "demo/app.py"]
