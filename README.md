# Object Detector API

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14_CPU-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-linux%2Farm64-2496ED?logo=docker&logoColor=white)

PyTorch ile eğitilmiş bir nesne sınıflandırma ve konumlandırma modelini **FastAPI** üzerinden sunan, **Docker** ile tek komutla çalışan çıkarım (inference) servisi. İmaj, **ARM tabanlı macOS (Apple Silicon)** için yapılandırılmıştır.

Servis, yüklenen bir görüntüdeki nesnenin sınıfını (`airplane`, `face`, `motorcycle`), olasılığını ve görüntü üzerindeki konumunu (bounding box) JSON olarak döndürür.

---

## Hızlı Başlangıç

**Gereksinim:** [Docker Desktop](https://www.docker.com/products/docker-desktop/)

```bash
git clone https://github.com/Sudekobilay/object-detector-fastapi.git
cd object-detector-fastapi
docker-compose up
```

Kayıtlarda `Uvicorn running on http://0.0.0.0:7001` satırı göründüğünde servis hazırdır.

| Adres | İçerik |
|---|---|
| http://localhost:7001 | Etkileşimli API belgesi (Swagger) |
| http://localhost:7001/health | Servis durumu |

İlk çalıştırmada imaj oluşturulur; bağımlılıklar ve ResNet50 ImageNet ağırlıkları indirilir. Sonraki çalıştırmalar doğrudan başlar.

---

## API

### `POST /predict`

Görüntüdeki nesneyi sınıflandırır ve konumlandırır.

- **İstek:** `multipart/form-data`, `file` alanında görüntü (JPEG, PNG vb., en fazla 10 MB)
- **Yanıt:** `application/json`

```bash
curl -F "file=@examples/face.jpg" http://localhost:7001/predict
```

```json
{
  "filename": "face.jpg",
  "label": "face",
  "probability": 1.0,
  "probabilities": { "airplane": 0.0, "face": 1.0, "motorcycle": 0.0 },
  "bbox": { "x_min": 233, "y_min": 58, "x_max": 438, "y_max": 342 },
  "image_size": { "width": 642, "height": 424 },
  "inference_ms": 31691.8
}
```

| Alan | Tür | Açıklama |
|---|---|---|
| `label` | `string` | Tahmin edilen sınıf |
| `probability` | `float` | Tahmin edilen sınıfın olasılığı (0–1) |
| `probabilities` | `object` | Tüm sınıfların olasılıkları |
| `bbox` | `object` | Nesnenin kutusu; orijinal görüntünün piksel koordinatlarında |
| `image_size` | `object` | Orijinal görüntünün boyutu |
| `inference_ms` | `float` | Ön işleme ve model süresi (milisaniye) |

> Örnek yanıt, ARM imajının bir x86 bilgisayarda emülasyonla çalıştırılmasıyla alınmıştır; `inference_ms` değerinin yüksekliği emülasyondan kaynaklanır.

**Hata yanıtları**

| Kod | Durum |
|---|---|
| `400` | Boş dosya veya görüntü olarak okunamayan dosya |
| `413` | Dosya 10 MB sınırını aşıyor |
| `422` | İstekte `file` alanı yok |

### `GET /health`

Servisin ve modelin durumunu döndürür.

```json
{ "status": "ok", "model_loaded": true, "classes": ["airplane", "face", "motorcycle"] }
```

---

## Mimari

```mermaid
flowchart LR
    A["İstemci"] -->|"POST /predict<br/>görüntü"| B["FastAPI"]
    B --> C["Ön işleme<br/>RGB · 224×224 · ImageNet normalizasyonu"]
    C --> D["ResNet50 omurgası<br/>ImageNet ağırlıkları"]
    D -->|"2048×7×7 özellik haritası"| E["Kutu başlığı"]
    D -->|"global average pooling · 2048"| F["Sınıflandırma başlığı"]
    E --> G["JSON yanıt"]
    F --> G
```

- Model, servis başlarken **bir kez** belleğe yüklenir; her istek yalnızca ileri geçiş (forward pass) yapar.
- Ön işleme, modelin eğitimindeki adımlarla birebir aynıdır (OpenCV ile okuma, BGR → RGB, 224×224, ImageNet normalizasyonu).
- Kutu başlığı, konum bilgisini koruyan pooling öncesi 7×7 özellik haritasını kullanır; sınıflandırma başlığı ortalaması alınmış özellik vektörünü kullanır.

---

## Model

Model, Caltech-101'in `airplanes`, `Faces` ve `Motorbikes` sınıflarıyla Google Colab üzerinde eğitilmiştir ([referans çalışma](https://pyimagesearch.com/2021/11/01/training-an-object-detector-from-scratch-in-pytorch/)).

| Metrik (test kümesi, 305 görüntü) | Değer |
|---|---|
| Sınıflandırma doğruluğu | %100 |
| Ortalama IoU | 0.89 |
| IoU ≥ 0.5 olan görüntü oranı | %100 |

**Model ağırlıkları.** Omurga eğitim boyunca tamamen donuk tutulmuş, BatchNorm katmanları da `eval` modunda kalmıştır. Bu nedenle omurga ağırlıkları torchvision'ın standart `ResNet50_Weights.IMAGENET1K_V2` ağırlıklarıyla **birebir aynıdır** ve repoda yalnızca eğitilen başlıklar bulunur (`models/detector_heads.pth`, 14 MB). Tam model dosyası (108 MB) GitHub'ın dosya boyutu sınırını aştığı için bu yol seçilmiştir. Omurga ağırlıkları imaj oluşturulurken indirilip imaja gömülür; servis çalışırken internet bağlantısı gerekmez.

Bu ayrıştırma eğitim ortamında doğrulanmıştır: omurganın 318 tensörünün tamamı ImageNet ağırlıklarıyla aynıdır ve yeniden kurulan model tam modelle birebir aynı çıktıyı üretir.

---

## Apple Silicon (ARM64) Desteği

- `docker-compose.yml` içinde `platform: linux/arm64` tanımlıdır; Apple Silicon Mac'lerde imaj yerel (native) olarak oluşturulur ve çalışır.
- Taban imaj (`python:3.12-slim`) ve tüm bağımlılıklar `linux/arm64` paketlerine sahiptir.
- PyTorch'un **yalnızca CPU** sürümü kullanılır; GPU kütüphaneleri olmadığı için imaj küçük kalır.
- Intel/AMD işlemcili bilgisayarlarda Docker Desktop aynı imajı emülasyonla çalıştırır; servis çalışır ancak belirgin şekilde yavaştır.
- Kapsayıcı kayıtlarında `Can't open MIDR_EL1 sysfs entry` uyarısı görülebilir. PyTorch'un ARM sürümünün, sanal/emüle edilmiş ortamlarda işlemci modelini okuyamamasından kaynaklanan zararsız bir uyarıdır; servisin çalışmasını etkilemez.

---

## Doğrulama

Servis, ARM imajı x86 bir bilgisayarda emülasyonla çalıştırılarak, repo sıfırdan klonlanıp `docker-compose up` ile test edilmiştir. `examples/` klasöründeki görüntüler için servisin yanıtları, modelin eğitim ortamındaki tahminleriyle karşılaştırılmıştır:

| Görüntü | Eğitim ortamı | Servis (`linux/arm64`) |
|---|---|---|
| `airplane.jpg` | airplane · 0.9998 · (50, 28, 349, 112) | aynı |
| `face.jpg` | face · 1.0 · (232, 58, 438, 343) | face · 1.0 · (233, 58, 438, 342) |
| `motorcycle.jpg` | motorcycle · 1.0 · (31, 15, 233, 139) | aynı |

Sınıf ve olasılıklar aynıdır. `face.jpg` kutusundaki 1 piksellik fark, farklı işlemci mimarileri ve kütüphane sürümleri arasındaki çok küçük kayan nokta farklarının piksele yuvarlamayı etkilemesinden kaynaklanır.

---

## Proje Yapısı

```
object-detector-fastapi/
├── app/
│   ├── main.py              # FastAPI uygulaması ve uç noktalar
│   └── model.py             # Model tanımı, ön işleme ve çıkarım
├── models/
│   └── detector_heads.pth   # Eğitilen başlıkların ağırlıkları
├── examples/                # Her sınıftan bir test görüntüsü
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Kısıtlar

- Model, her görüntüde **tek bir nesne** bulunduğunu varsayar.
- Her girdi üç sınıftan birine atanır; bu sınıflar dışındaki görüntüler için de bir tahmin üretilir.

## Kaynaklar

- Model eğitimi: [PyImageSearch – Training an Object Detector from Scratch in PyTorch](https://pyimagesearch.com/2021/11/01/training-an-object-detector-from-scratch-in-pytorch/)
- Servis yapısı: [ashmibanerjee/img-classifier-fastapi](https://github.com/ashmibanerjee/img-classifier-fastapi)
- Örnek görüntüler: Caltech-101 veri setinin test bölümünden alınmıştır (eğitimde kullanılmamıştır).
