# Apache Spark Tabanlı Türkçe Haber Sınıflandırması

## Çok Sınıflı Lojistik Regresyon ve Çok Katmanlı Algılayıcı Modellerinin Başarım ve Ölçeklenebilirlik Analizi

**Aslı Şemşimoğlu**

Afyon Kocatepe Üniversitesi  
Bilgisayar Mühendisliği Tezli Yüksek Lisans  
Büyük Veri Analitiği Dersi – Final Projesi  
2026–2027

## Araştırmanın Amacı

Bu çalışmada Türkçe haber metinlerinin çok sınıflı sınıflandırılması için Apache Spark MLlib tabanlı Multinomial Logistic Regression ve Keras tabanlı Multilayer Perceptron yöntemlerinin karşılaştırmalı başarım ve hesaplama performansı incelenmektedir.

## Veri Seti

Çalışmada 4.900 Türkçe haber metninden ve yedi kategoriden oluşan TTC-4900 veri seti kullanılmaktadır.

- [Veri seti kaynağı](https://huggingface.co/datasets/savasy/ttc4900)
- [Veri yapılandırması](configs/dataset.json)
- [Veri indirme](src/data/download_dataset.py)
- [Veri hazırlama](src/data/prepare_dataset.py)
- [Veri bütünlüğü manifesti](artifacts/metrics/dataset_manifest.json)

## Deneysel Tasarım

- Apache Spark DataFrame ve Pipeline API
- Türkçe metin normalizasyonu
- TF-IDF öznitelik çıkarımı
- Katmanlı eğitim ve test bölme
- Çok sınıflı lojistik regresyon
- Çok katmanlı algılayıcı
- Hiperparametre optimizasyonu
- Başarım ve ölçeklenebilirlik analizi

## Tekrar Üretilebilirlik

Veri setinin kaynak revizyonu ve SHA-256 değeri sabitlenmiştir. Tekrarlanan metinler, çelişkili etiketler ve eğitim-test veri sızıntısı denetlenmektedir.
