# Credit Card Fraud Detection (Imbalanced Classification)

Bu repo, aşırı dengesiz (highly imbalanced) kredi kartı işlem verisi üzerinde **fraud tespiti** için sınıflandırma modellerini (özellikle **Recall / PR-AUC** odağında) karşılaştıran bir çalışmayı içerir.

## İçerik

- `Fraud_Detector.ipynb`: Veri analizi, özellik mühendisliği ve modelleme akışı

## Veri Seti

Notebook, veri dosyasını **aynı klasörden** okumayı bekler:

- `creditcard.csv`

Bu dosya genelde Kaggle “Credit Card Fraud Detection” veri setidir. Lisans/boyut nedeniyle repo’ya eklenmemelidir (bu yüzden `.gitignore` içinde).

## Kurulum

Python 3.10+ önerilir.

```bash
python -m venv .venv
```

Windows (PowerShell):

```bash
.venv\Scripts\Activate.ps1
```

Bağımlılıkları kur:

```bash
pip install -r requirements.txt
```

Jupyter’ı çalıştır:

```bash
pip install notebook
jupyter notebook
```

## Çalıştırma

1. `creditcard.csv` dosyasını bu klasöre koyun: `Credit_Card_Fraud_Detection_Classification/`
2. `Fraud_Detector.ipynb` notebook’unu açıp hücreleri sırayla çalıştırın.

## Notlar

- Veri aşırı dengesiz olduğu için **Accuracy tek başına yanıltıcıdır**; notebook’ta PR-AUC/Recall gibi metrikler öne çıkarılır.
