# Environnement CPU pour entraîner, évaluer et lancer la démo sans GPU.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# torch/torchvision en version CPU (image plus légère, pas de dépendance CUDA)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0 torchvision==0.29.2

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Les poids pré-entraînés de Mask R-CNN (torchvision) sont mis en cache dans le repo monté,
# pour ne pas les retélécharger à chaque conteneur.
ENV TORCH_HOME=/workspace/.cache/torch \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    GRADIO_SERVER_NAME=0.0.0.0

EXPOSE 7860
