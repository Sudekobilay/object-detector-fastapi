"""Object Detector çıkarım servisi (FastAPI).

Uç noktalar:
- GET  /         -> Swagger arayüzüne (/docs) yönlendirir
- GET  /health   -> servis ve model durumu
- POST /predict  -> yüklenen görüntü için sınıf, olasılık ve bounding box (JSON)
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from .model import Detector

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

detector: Detector | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    detector = Detector()  # model servis başlarken bir kez yüklenir
    yield


app = FastAPI(
    title="Object Detector API",
    version="1.0.0",
    description="Caltech-101 (airplane / face / motorcycle) üzerinde eğitilmiş ResNet50 tabanlı "
                "nesne sınıflandırma ve konumlandırma modeli için çıkarım servisi.",
    lifespan=lifespan,
)


class BoundingBox(BaseModel):
    x_min: int
    y_min: int
    x_max: int
    y_max: int


class ImageSize(BaseModel):
    width: int
    height: int


class Prediction(BaseModel):
    filename: str | None = Field(description="Yüklenen dosyanın adı")
    label: str = Field(description="Tahmin edilen sınıf")
    probability: float = Field(description="Tahmin edilen sınıfın olasılığı (0-1)")
    probabilities: dict[str, float] = Field(description="Tüm sınıfların olasılıkları")
    bbox: BoundingBox = Field(description="Nesnenin kutusu (orijinal görüntü pikselleri)")
    image_size: ImageSize
    inference_ms: float = Field(description="Ön işleme + model süresi (ms)")



@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", summary="Servis durumu")
def health():
    """Servisin çalıştığını ve modelin yüklü olduğunu doğrular."""
    return {"status": "ok", "model_loaded": detector is not None,
            "classes": detector.classes if detector else []}


@app.post(
    "/predict",
    response_model=Prediction,
    summary="Görüntüdeki nesneyi sınıflandır ve konumlandır",
    responses={400: {"description": "Boş dosya veya görüntü olarak okunamayan dosya"},
               413: {"description": "Dosya 10 MB sınırını aşıyor"}},
)
def predict(file: UploadFile = File(description="Sınıflandırılacak görüntü (JPEG, PNG vb., en fazla 10 MB)")):
    """Yüklenen görüntü için tahmin edilen sınıfı, olasılığını, tüm sınıfların olasılıklarını
    ve nesnenin bounding box koordinatlarını (orijinal görüntü pikselleri) döndürür."""
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Boş dosya yüklendi.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Dosya 10 MB sınırını aşıyor.")
    try:
        result = detector.predict(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Prediction(filename=file.filename, **result)
