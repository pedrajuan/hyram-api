FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies needed by some scientific packages
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY hyram_physics_decoupled_v1_0.py .

# Expose port (Render sets $PORT dynamically)
EXPOSE 10000

# Start the API
CMD uvicorn hyram_physics_decoupled_v1_0:app --host 0.0.0.0 --port ${PORT:-10000}
# Expose port (Render sets $PORT dynamically)
EXPOSE 10000

# Start the API
CMD uvicorn hyram_physics_decoupled_v1_0:app --host 0.0.0.0 --port ${PORT:-10000}
