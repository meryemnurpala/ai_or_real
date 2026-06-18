# AI Görsel Dedektörü (AI or Real)

Yapay zekâ tarafından üretilmiş görseller ile gerçek fotoğrafları ayırt eden derin öğrenme projesi. MobileNet V3 Small mimarisi kullanılarak eğitilen model, yüklenen görsellerin **AI üretimi** mi yoksa **gerçek** mi olduğunu olasılık skorlarıyla tahmin eder.

## Özellikler

- **İkili sınıflandırma:** `fake` (AI üretimi) ve `real` (gerçek görsel)
- **Transfer learning:** Önceden eğitilmiş MobileNet V3 Small modeli
- **Web arayüzü:** Streamlit tabanlı kullanıcı dostu görsel analiz uygulaması
- **Model değerlendirme:** Accuracy, confusion matrix ve classification report metrikleri
- **Veri seti hazırlama:** Birden fazla kaynaktan görsel toplayıp train/val bölümüne ayırma

## Proje Yapısı

```
├── app.py                 # Streamlit web uygulaması
├── train_model.py         # Model eğitimi
├── evaluate_model.py      # Model değerlendirme (MobileNet V3)
├── test_model.py          # Model testi (EfficientNet B0)
├── predict.py             # Tek görsel tahmini
├── dataset_hazirla.py     # Veri seti oluşturma scripti
├── kontrol.py             # Veri seti istatistikleri
├── best_ai_detector_v2.pth  # Eğitilmiş model ağırlıkları (MobileNet V3)
├── best_ai_detector.pth     # Eski model ağırlıkları (EfficientNet B0)
└── final_dataset/         # Eğitim ve doğrulama görselleri (git'e dahil değil)
    ├── train/
    │   ├── fake/
    │   └── real/
    └── val/
        ├── fake/
        └── real/
```

## Gereksinimler

- Python 3.8+
- CUDA destekli GPU (isteğe bağlı, CPU ile de çalışır)

## Kurulum

```bash
git clone https://github.com/meryemnurpala/ai_or_real.git
cd ai_or_real
pip install -r requirements.txt
```

## Kullanım

### Web Uygulaması

Eğitilmiş modeli kullanarak görsel yükleyip analiz edin:

```bash
streamlit run app.py
```

Tarayıcıda açılan arayüze bir görsel yükleyin; uygulama AI/gerçek olasılık skorlarını gösterir.

### Model Eğitimi

Veri seti hazır olduktan sonra:

```bash
python train_model.py
```

Eğitim sırasında en iyi doğruluk skoruna sahip model `best_ai_detector_v2.pth` dosyasına kaydedilir.

### Model Değerlendirme

```bash
python evaluate_model.py
```

### Veri Seti Hazırlama

`dataset_hazirla.py` scripti, farklı kaynaklardan görselleri toplayıp `final_dataset` klasörüne train/val olarak böler. Kaynak yollarını kendi ortamınıza göre düzenlemeniz gerekir.

### Veri Seti Kontrolü

```bash
python kontrol.py
```

## Model Detayları

| Özellik | Değer |
|---------|-------|
| Mimari | MobileNet V3 Small |
| Giriş boyutu | 224 × 224 |
| Sınıf sayısı | 2 (fake, real) |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch size | 64 |
| Epoch | 5 |

## Veri Seti Kaynakları

Model aşağıdaki kaynaklardan derlenen görsellerle eğitilmiştir:

**Gerçek (real):**
- Real and Fake Face Detection
- CIFAKE (REAL)
- Intel Image Classification
- CelebA
- Natural Images

**Yapay zekâ (fake):**
- Real and Fake Face Detection (fake)
- CIFAKE (FAKE)
- DiffusionDB

## Lisans

Bu proje eğitim amaçlı geliştirilmiştir.

## Geliştirici

[Meryem Nur Pala](https://github.com/meryemnurpala)
