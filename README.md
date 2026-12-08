# Object Detector API (FastAPI + Docker)

Caltech-101'in **airplane / face / motorcycle** sınıfları üzerinde PyTorch ile eğitilmiş nesne sınıflandırma ve konumlandırma modelini bir **FastAPI** servisi olarak sunar. Servis Docker kapsayıcısında çalışır ve **ARM tabanlı macOS (Apple Silicon)** için yapılandırılmıştır.

Yüklenen bir görüntü için servis; tahmin edilen sınıfı, olasılığını, tüm sınıfların olasılıklarını ve nesnenin **bounding box** koordinatlarını JSON olarak döndürür.

## Hızlı başlangıç

Gereksinim: [Docker Desktop](https://www.docker.com/products/docker-desktop/)

```bash
git clone https://github.com/Sudekobilay/object-detector-fastapi.git
cd object-detector-fastapi
docker-compose up
```

Terminalde `Uvicorn running on http://0.0.0.0:7001` satırı görüldüğünde servis hazırdır:

- **Etkileşimli API arayüzü (Swagger):** http://localhost:7001/docs  → `POST /predict` → *Try it out* → görüntü seç → *Execute*
- **Durum kontrolü:** http://localhost:7001/health

İlk çalıştırmada imaj oluşturulur (bağımlılıklar ve ResNet50 ImageNet ağırlıkları indirilir); sonraki çalıştırmalar anında başlar.

## Kullanım

Repodaki örnek görüntülerle komut satırından:

```bash
curl -F "file=@examples/face.jpg" http://localhost:7001/predict
```

Örnek cevap:

```json
{
  "filename": "face.jpg",
  "label": "face",
  "probability": 1.0,
  "probabilities": {"airplane": 0.0, "face": 1.0, "motorcycle": 0.0},
  "bbox": {"x_min": 233, "y_min": 58, "x_max": 438, "y_max": 342},
  "image_size": {"width": 642, "height": 424},
  "inference_ms": 31691.8
}
```

> Bu cevap, ARM imajının bir Windows (x86) bilgisayarda Docker Desktop emülasyonuyla çalıştırılmasıyla alınmıştır; `inference_ms` değerinin yüksek olması bu emülasyondan kaynaklanır. Apple Silicon Mac'lerde imaj yerel (native) çalıştığı için bu ek yük oluşmaz.

| Alan | Açıklama |
|---|---|
| `label` | Tahmin edilen sınıf: `airplane`, `face` veya `motorcycle` |
| `probability` | Tahmin edilen sınıfın olasılığı (0–1) |
| `probabilities` | Üç sınıfın olasılıkları |
| `bbox` | Nesnenin kutusu, orijinal görüntünün piksel koordinatlarında |
| `image_size` | Orijinal görüntünün boyutu |
| `inference_ms` | Ön işleme + model süresi (milisaniye) |

### Uç noktalar

| Metot | Yol | Açıklama |
|---|---|---|
| `POST` | `/predict` | `multipart/form-data` ile `file` alanında görüntü (JPEG, PNG vb., en fazla 10 MB) |
| `GET` | `/health` | Servis ve model durumu |
| `GET` | `/docs` | Swagger arayüzü (`/` buraya yönlendirir) |

Hatalı girdiler anlamlı HTTP kodlarıyla cevaplanır: geçersiz/boş dosya `400`, 10 MB üzeri `413`, dosya eksik `422`.

## Model

Model, Google Colab üzerinde eğitilmiştir (referans: [PyImageSearch – Training an Object Detector from Scratch in PyTorch](https://pyimagesearch.com/2021/11/01/training-an-object-detector-from-scratch-in-pytorch/)):

- **Omurga:** ImageNet ile önceden eğitilmiş ResNet50 (donuk)
- **Sınıflandırma başlığı:** global average pooling sonrası 2048 boyutlu vektör → 3 sınıf
- **Kutu başlığı:** pooling öncesindeki 2048×7×7 özellik haritası → normalize kutu koordinatları. Bu tasarım, global average pooling'in konum bilgisini kaybettirmesinden kaynaklanan kutu hatasını gidermek için seçilmiştir.
- **Test sonuçları:** sınıflandırma doğruluğu %100, ortalama IoU 0.89, görüntülerin %100'ünde IoU ≥ 0.5

### Neden yalnızca başlık ağırlıkları?

Eğitim sırasında omurga tamamen donuk tutulmuş ve BatchNorm katmanları `eval` modunda kalmıştır; bu nedenle omurga ağırlıkları torchvision'ın standart `ResNet50_Weights.IMAGENET1K_V2` ağırlıklarıyla **birebir aynıdır**. Repoda yalnızca eğitilen başlıklar bulunur (`models/detector_heads.pth`, 14 MB; tam model 108 MB olduğundan GitHub sınırını aşar). Omurga ağırlıkları imaj oluşturulurken indirilip imaja gömülür, böylece servis çalışırken internet bağlantısı gerekmez.

Bu ayrıştırma eğitim ortamında doğrulanmıştır: omurganın 318 tensörünün tamamı ImageNet ağırlıklarıyla aynıdır ve "ImageNet omurgası + başlıklar" ile kurulan model, tam modelle birebir aynı çıktıyı üretir.

## ARM (Apple Silicon) uyumluluğu

- `docker-compose.yml` içinde `platform: linux/arm64` tanımlıdır; Apple Silicon Mac'lerde imaj yerel (native) olarak oluşturulur ve çalışır.
- Taban imaj (`python:3.12-slim`) ve tüm bağımlılıklar `linux/arm64` paketlerine sahiptir.
- PyTorch'un **yalnızca CPU** sürümü kullanılır (GPU kütüphaneleri olmadan), bu da imajı küçük tutar.
- Intel/AMD işlemcili bilgisayarlarda Docker Desktop aynı imajı emülasyonla çalıştırır; çalışır ancak belirgin şekilde yavaştır. Servis bu şekilde Windows (x86) üzerinde test edilmiştir.
- Emülasyon altında kayıtlarda `Can't open MIDR_EL1 sysfs entry` uyarısı görülebilir. PyTorch'un işlemci modelini okuyamamasından kaynaklanan zararsız bir uyarıdır; Apple Silicon'da görülmez.

## Doğrulama

`examples/` klasöründeki üç görüntü için servisin cevapları, modelin eğitim ortamında (Colab) aynı görüntüler için ürettiği tahminlerle karşılaştırılmıştır:

| Görüntü | Eğitim ortamı | Servis (Docker, `linux/arm64`) |
|---|---|---|
| `airplane.jpg` | airplane, 0.9998, kutu (50, 28, 349, 112) | aynı |
| `face.jpg` | face, 1.0, kutu (232, 58, 438, 343) | face, 1.0, kutu (233, 58, 438, 342) |
| `motorcycle.jpg` | motorcycle, 1.0, kutu (31, 15, 233, 139) | aynı |

Sınıf ve olasılıklar aynıdır. `face.jpg` kutusundaki 1 piksellik fark, farklı işlemci mimarileri ve OpenCV sürümleri arasındaki çok küçük kayan nokta farklarının piksele yuvarlamayı etkilemesinden kaynaklanır.

## Proje yapısı

```
├── app/
│   ├── main.py            # FastAPI uygulaması ve uç noktalar
│   └── model.py           # Model tanımı, ön işleme ve çıkarım
├── models/
│   └── detector_heads.pth # Eğitilen başlıkların ağırlıkları
├── examples/              # Her sınıftan bir örnek görüntü
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Notlar

- Ön işleme eğitimdekiyle birebir aynıdır: OpenCV ile okuma, BGR → RGB, 224×224, ImageNet normalizasyonu.
- Model, her görüntüde **tek bir nesne** olduğunu varsayar ve her girdiyi üç sınıftan birine atar; bu sınıflar dışındaki görüntüler için de bir tahmin üretir.
- Kapsayıcı, root olmayan bir kullanıcıyla çalışır.
- `examples/` klasöründeki görüntüler Caltech-101 veri setinin test bölümünden alınmıştır (eğitimde kullanılmamıştır).
- API yapısı için referans: [ashmibanerjee/img-classifier-fastapi](https://github.com/ashmibanerjee/img-classifier-fastapi)
