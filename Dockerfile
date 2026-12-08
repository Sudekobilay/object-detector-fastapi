FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_HOME=/opt/torch

WORKDIR /code

COPY requirements.txt .
RUN pip install -r requirements.txt

# ResNet50 omurgasının ImageNet ağırlıkları imaja gömülür; servis çalışırken internet gerekmez.
RUN python -c "from torchvision.models import ResNet50_Weights; ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False)"

COPY app ./app
COPY models ./models

RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 7001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7001"]
