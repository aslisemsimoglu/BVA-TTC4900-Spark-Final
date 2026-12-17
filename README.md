<div align="center">

# Apache Spark ile Türkçe Haber Sınıflandırması

**Çok Sınıflı Lojistik Regresyon ve Çok Katmanlı Algılayıcı Modellerinin Başarım ve Ölçeklenebilirlik Analizi**

![Python](https://img.shields.io/badge/Python-3.11.18-3776AB)
![PySpark](https://img.shields.io/badge/PySpark-3.5.3-E25A1C)
![Spark JVM](https://img.shields.io/badge/Spark_JVM-3.5.5-E25A1C)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18.0-FF6F00)
![Keras](https://img.shields.io/badge/Keras-3.8.0-D00000)
![TTC4900](https://img.shields.io/badge/TTC--4900-7_sınıf-555555)

**Aslı Şemşimoğlu · 250763501**

Afyon Kocatepe Üniversitesi  
Bilgisayar Mühendisliği Tezli Yüksek Lisans  
Büyük Veri Analitiği | 2026–2027 Final Projesi  
Dr. Öğr. Üyesi Ebru Aydoğan

[Akademik rapor (PDF)](reports/BVA_Final_Raporu_250763501.pdf) · [Düzenlenebilir rapor (DOCX)](reports/BVA_Final_Raporu_250763501.docx) · [Ana notebook](notebooks/BVA_Final_250763501.ipynb) · [Ölçeklenebilirlik notebook'u](notebooks/BVA_Olceklenebilirlik_250763501.ipynb)

</div>

---

## İçindekiler

- [Araştırmanın Amacı](#araştırmanın-amacı)
- [Veri Seti](#veri-seti)
- [Deney Ortamı](#deney-ortamı)
- [Mimari ve Yöntem](#mimari-ve-yöntem)
- [Hiperparametre Seçimi](#hiperparametre-seçimi)
- [Nihai Bulgular](#nihai-bulgular)
- [Görsel Analiz](#görsel-analiz)
- [İstatistiksel Karşılaştırma](#istatistiksel-karşılaştırma)
- [Ölçeklenebilirlik](#ölçeklenebilirlik)
- [Tekrar Üretilebilirlik](#tekrar-üretilebilirlik)
- [Dosya Kataloğu](#dosya-kataloğu)
- [Sınırlılıklar](#sınırlılıklar)
- [Kaynaklar](#kaynaklar)

## Araştırmanın Amacı

Türkçe haber metinlerinin konu sınıflandırmasında Spark MLlib Multinomial Logistic Regression (LR) ve Keras Multilayer Perceptron (MLP) yaklaşımları ortak bir dağıtık metin öznitelik hattında karşılaştırılmıştır. Başarımın yanı sıra eğitim/çıkarım süresi, süreç ağacı bellek ölçümleri ve yerel paralellik davranışı incelenmiştir.

Araştırmanın üç temel sorusu şunlardır:

1. Aynı öznitelikler ve bağımsız test kümesi altında LR ve MLP'nin başarı farkı nedir?
2. Görece daha karmaşık bir ağın başarım artışı hesaplama maliyetini nasıl değiştirir?
3. Yerel Spark paralellik ayarı ve kontrollü veri çoğaltma sistem performansını nasıl etkiler?

## Veri Seti

Yönergede TTC-3600 adı yer alsa da verilen kaynak bağlantısı [TTC-4900](https://huggingface.co/datasets/savasy/ttc4900) derlemine aittir. Bu nedenle bağlantıdaki 4.900 kayıt kullanılmıştır. Veri revizyonu `236e17b0c497ceb5437c175cb1ffaae201bfb287` olarak sabitlenmiştir.

| Kategori | Ham | Temiz | Eğitim | Test |
|---|---:|---:|---:|---:|
| Siyaset | 700 | 690 | 552 | 138 |
| Dünya | 700 | 677 | 542 | 135 |
| Ekonomi | 700 | 690 | 552 | 138 |
| Kültür | 700 | 566 | 453 | 113 |
| Sağlık | 700 | 632 | 506 | 126 |
| Spor | 700 | 636 | 509 | 127 |
| Teknoloji | 700 | 647 | 518 | 129 |
| **Toplam** | **4900** | **4538** | **3632** | **906** |

Bir çelişkili etiket grubunda iki kayıt ve 360 tekrarlı kayıt çıkarılmıştır. Geçersiz kayıt bulunmamıştır. Tohum 42 ile katmanlı yaklaşık %80/%20 bölme gerçekleştirilmiş, eğitim ve test kümelerinde ortak doküman bulunmamıştır. Bu denetim normalleştirilmiş tam metin eşleşmesine dayanmaktadır; yakın tekrarları semantik olarak dışlama garantisi vermez.

![Sınıf dağılımı](artifacts/figures/class_distribution.png)

[Veri kaynağı yapılandırması](configs/dataset.json) · [SHA-256 veri manifesti](artifacts/metrics/dataset_manifest.json) · [Sınıf dağılımı tablosu](artifacts/tables/class_distribution.csv)

## Deney Ortamı

| Bileşen | Kaydedilen yapılandırma |
|---|---|
| İşletim sistemi | Windows |
| İşlemci | Intel64 Family 6 Model 154, 16 mantıksal işlemci |
| RAM | 15,71 GiB |
| Python | 3.11.18 |
| PySpark paketi / Spark JVM | 3.5.3 / 3.5.5 |
| TensorFlow / Keras | 2.18.0 / 3.8.0 |
| Spark ana deney | local[4], 8 shuffle partition |
| Keras | Yerel CPU, 4 intra-op thread |
| Rastgelelik tohumu | 42 |

Python paket sürümü ve çalışırken raporlanan JVM sürümü birbirinden farklıdır; bu iki değer sonuç manifestinde ayrı olarak korunmaktadır. Yeni bir ortamda Spark JVM sürümü ayrıca doğrulanmalıdır.

[Deney ortamı manifesti](artifacts/metrics/environment.json)

## Mimari ve Yöntem

```mermaid
flowchart TD
    A[TTC-4900 Parquet] --> B[Spark DataFrame]
    B --> C[Türkçe normalizasyon ve tekrar denetimi]
    C --> D[Katmanlı eğitim ve test ayrımı]
    D --> E[RegexTokenizer ve Türkçe StopWordsRemover]
    E --> F[HashingTF 4096]
    F --> G[IDF ve L2 normalizasyonu]
    G --> H[Spark MLlib Multinomial LR]
    G --> I[Sınırlı float32 aktarımı ve tf.data]
    I --> J[Keras MLP]
    H --> K[Bağımsız test değerlendirmesi]
    J --> K
```

**Ortak öznitelik hattı:** RegexTokenizer, 53 Türkçe stopword, HashingTF (4096), IDF (minDocFreq=2) ve L2 normalizasyon. IDF yalnızca ilgili eğitim altkümesi üzerinde öğrenilmiştir. ML modeli Pipeline API üzerinden, MLP ise Spark'tan elde edilen özniteliklerin boyut denetimli float32 aktarımı ile tf.data mini-batch hattı üzerinden eğitilmiştir. MLP çok düğümlü dağıtık sinir ağı eğitimi değildir.

[Öznitelik yapılandırması](artifacts/metrics/feature_config.json)

## Hiperparametre Seçimi

**LR:** Altı regParam/elasticNetParam kombinasyonu × üç fold; ölçüt ağırlıklı F1. Seçilen regParam=0,001, elasticNetParam=0, maxIter=60, family=multinomial. Ortalama çapraz doğrulama ağırlıklı F1: 0,8676.

**MLP:** Üç aday, 2.420 iç eğitim ve 1.212 doğrulama kaydı. Adaylar doğrulama kaybına göre seçilmiştir.

| Aday | Gizli katmanlar | Dropout | Batch | En iyi epoch | Val loss | Val accuracy |
|---|---|---:|---:|---:|---:|---:|
| **MLP-A** | 128 | 0,20 | 32 | 14 | **0,3693** | %88,04 |
| MLP-B | 128, 64 | 0,25 | 32 | 5 | 0,3793 | %87,62 |
| MLP-C | 128, 64 | 0,25 | 64 | 8 | 0,3800 | %87,95 |

Seçilen 525.319 parametreli MLP-A (4096 → 128 → 7), Adam (0,001), ReLU, softmax ve sparse categorical cross-entropy kullanılarak tüm dış eğitim kümesinde 14 epoch yeniden eğitilmiştir. Test kümesi model seçimine katılmamıştır.

[LR arama sonuçları](artifacts/experiments/lr_cross_validation.csv) · [LR nihai yapılandırması](artifacts/metrics/lr_training.json) · [MLP arama sonuçları](artifacts/experiments/mlp_validation_search.csv) · [MLP nihai yapılandırması](artifacts/metrics/mlp_training.json) · [Doğrulama geçmişleri](artifacts/experiments/mlp_validation_histories.json) · [Nihai eğitim geçmişi](artifacts/experiments/mlp_final_training_history.json)

## Nihai Bulgular

| Ölçüt | Spark Multinomial LR | Keras MLP |
|---|---:|---:|
| Accuracy | %86,53 | **%87,97** |
| Macro Precision | %86,67 | **%88,13** |
| Macro Recall | %86,54 | **%88,03** |
| Macro F1 | %86,55 | **%87,99** |
| Weighted Precision | %86,59 | **%88,09** |
| Weighted Recall | %86,53 | **%87,97** |
| Weighted F1 | %86,51 | **%87,94** |
| Macro ROC-AUC (OvR) | 0,9826 | **0,9862** |
| Eğitim (sn) | **6,059** | 11,993 |
| Çıkarım (sn) | **0,534** | 0,657 |
| Çıkarım (ms/kayıt) | **0,590** | 0,725 |
| Eğitim tepe RSS (MiB) | **1494,65** | 1674,05 |
| Doğru tahmin | 784/906 | **797/906** |

![Model karşılaştırması](artifacts/figures/model_comparison.png)

MLP bu test bölmesinde daha yüksek skorlar elde etmiştir. MLP'nin nihai eğitim süresi LR'nin yaklaşık 1,98 katı, uçtan uca çıkarım süresi ise yaklaşık 1,23 katıdır. RSS süreç ağacı ölçümü, paylaşılan sayfaları da içerebilen yaklaşık bir bellek göstergesidir.

[Karşılaştırma tablosu (CSV)](artifacts/tables/model_comparison.csv) · [Tam metrikler (JSON)](artifacts/metrics/final_model_comparison.json)

## Görsel Analiz

### Karışıklık matrisleri

![Karışıklık matrisleri](artifacts/figures/confusion_matrices.png)

### MLP öğrenme eğrileri

![MLP eğitim ve doğrulama eğrileri](artifacts/figures/mlp_learning_curves.png)

### Sınıf bazlı F1

![Sınıf bazlı skorlar](artifacts/figures/per_class_f1.png)

Spor her iki model için en yüksek F1, Dünya en düşük F1 skoruna sahiptir. Teknoloji ve ekonomi kategorileri arasındaki karışmalar dikkat çekmektedir.

[Sınıf bazlı metrikler](artifacts/tables/per_class_metrics.csv) · [En sık karıştırılan sınıflar](artifacts/tables/most_common_confusions.csv)

## İstatistiksel Karşılaştırma

| Eşleştirilmiş gözlem | Kayıt |
|---|---:|
| İki model de doğru | 766 |
| Yalnızca LR doğru | 18 |
| Yalnızca MLP doğru | 31 |
| İki model de yanlış | 91 |

İki yönlü kesin McNemar testi **p=0,0854** vermiştir. LR−MLP doğruluk farkı -1,43 yüzde puan, 2.000 tekrarlı eşleştirilmiş bootstrap %95 güven aralığı yaklaşık [-2,98; 0,003] yüzde puandır. Böylece gözlenen farkın %5 düzeyinde istatistiksel anlamlılığı gösterilememiştir.

[Eşleştirilmiş karşılaştırma kaydı](artifacts/metrics/paired_comparison.json)

## Ölçeklenebilirlik

36 bağımsız Python/JVM sürecinde, yalnızca eğitim verisi ve dondurulmuş model parametreleri kullanılmıştır. Her farklı kombinasyon üç kez çalıştırılmıştır.

### Güçlü ölçeklenme

| local[n] | LR süre (sn) | LR hızlanma | MLP süre (sn) | MLP hızlanma |
|---:|---:|---:|---:|---:|
| 1 | 20,05 ± 7,85 | 1,00× | 18,63 ± 2,14 | 1,00× |
| 2 | 15,75 ± 2,83 | 1,27× | 23,64 ± 9,71 | 0,79× |
| 4 | 17,49 ± 10,25 | 1,15× | 16,36 ± 0,63 | 1,14× |
| 8 | 11,65 ± 1,21 | 1,72× | 15,15 ± 0,35 | 1,23× |

Sekiz partition sabit tutulmuştur. TensorFlow intra-op iş parçacığı ayarı çekirdek koşuluna eşleştirilmiştir; bu ayarlar fiziksel çekirdek sabitlemesi değildir. Ölçümlerde ideal doğrusal hızlanma gözlenmemiştir.

![Strong scaling](artifacts/figures/strong_scaling.png)

### Veri hacmi ölçeklenmesi

| Eğitim kayıtları | LR süre (sn) | LR RSS (MiB) | MLP süre (sn) | MLP RSS (MiB) |
|---:|---:|---:|---:|---:|
| 3.632 | 17,49 | 799,4 | 16,36 | 1217,2 |
| 7.264 | 13,61 | 870,9 | 25,94 | 1325,4 |
| 14.528 | 25,39 | 958,8 | 48,26 | 1721,3 |

Tekrarlar yeni bağımsız haber değildir; bu koşullardan sınıflandırma genellemesi çıkarılmaz. LR sürelerinin 1× ve 2× arasındaki tersliği ile yüksek standart sapmalar zaman ölçümünün değişkenliğini göstermektedir.

![Data scaling](artifacts/figures/data_scaling.png)

[36 ham deney kaydı](artifacts/experiments/scalability_runs.csv) · [Protokol ve checkpoint](artifacts/experiments/scalability_checkpoint.json) · [Güçlü ölçeklenme tablosu](artifacts/tables/strong_scaling.csv) · [Veri hacmi tablosu](artifacts/tables/data_scaling.csv) · [Özet metrikler](artifacts/metrics/scalability_summary.json)

## Tekrar Üretilebilirlik

Python 3.11 ve Java 17 gerekir. Python ortamı kurulduktan sonra proje kökünde:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name bva-final-2027 --display-name "Python - BVA Final 2027"
python scripts/validate_environment.py
python -m src.data.download_dataset
python -m src.data.prepare_dataset
```

İki notebook'un çıktıları kaydedilmiştir. Ana notebook doğrudan veri edinme/hazırlama dahil eğitim ve test işlemlerini gerçekleştirebilir.

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 --ExecutePreprocessor.kernel_name=bva-final-2027 notebooks/BVA_Final_250763501.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 --ExecutePreprocessor.kernel_name=bva-final-2027 notebooks/BVA_Olceklenebilirlik_250763501.ipynb
```

Ölçeklenebilirlik notebook'u mevcut, aynı protokole bağlı checkpoint kayıtlarından devam eder. Tamamen bağımsız yeni 36 koşulu ölçmek için mevcut `artifacts/experiments/scalability_checkpoint.json` dosyasını dışarıda yedekleyip proje dizinindeki kopyasını kaldırdıktan sonra yeniden çalıştırın. Çıktılar yeni ölçümlerle güncellenir. Süreler donanıma ve iş yüküne bağlı olarak değişebilir. Ham haberler yeniden yayımlanmaz; veri kartında lisans alanı belirsizdir.

## Dosya Kataloğu

| İçerik | Bağlantı |
|---|---|
| Ana akademik uygulama | [Çalıştırılmış notebook](notebooks/BVA_Final_250763501.ipynb) |
| Ölçeklenebilirlik | [Çalıştırılmış notebook](notebooks/BVA_Olceklenebilirlik_250763501.ipynb) |
| Nihai rapor | [PDF](reports/BVA_Final_Raporu_250763501.pdf) / [DOCX](reports/BVA_Final_Raporu_250763501.docx) |
| Veri edinme ve dağıtık hazırlama | [İndirme](src/data/download_dataset.py) / [Hazırlama](src/data/prepare_dataset.py) |
| Bağımlılıklar ve ortam | [requirements.txt](requirements.txt) / [Sistem kontrolü](scripts/validate_environment.py) |
| Deney kayıtları | [artifacts/experiments](artifacts/experiments/) |
| Metrikler | [artifacts/metrics](artifacts/metrics/) |
| Grafikler | [artifacts/figures](artifacts/figures/) |
| Sayısal tablolar | [artifacts/tables](artifacts/tables/) |

## Sınırlılıklar

TTC-4900 küçük bir haber derlemidir. Yerel Spark pilotu, çok makineli bir kümede eğitim hızlanmasının kanıtı değildir. MLP Spark'ın ürettiği öznitelikleri CPU'da yerel yoğun matrislerle kullanmaktadır. Deney yalnızca tek sabit test bölmesine dayanır; yaklaşık semantik tekrarlar ve farklı veri dağılımlarında performans bu kapsamda sınanmamıştır. Hesaplama maliyetleri ortam ve süreölçüm protokolüne özgüdür.

## Kaynaklar

1. [TTC-4900 veri kartı](https://huggingface.co/datasets/savasy/ttc4900).
2. Bakirov vd., [Scalable sentiment analytics](https://doi.org/10.3906/elk-1311-128), 2016.
3. JayaLakshmi ve Kishore, [Performance evaluation of DNN with other machine learning techniques in a cluster using Apache Spark and MLlib](https://doi.org/10.1016/j.jksuci.2018.09.022), 2022.
4. Omar ve Jumaa, [Distributed big data analysis using spark parallel data processing](https://doi.org/10.11591/eei.v11i3.3187), 2022.
5. Kanungo ve Singh, [A feature extraction based improved sentiment analysis on Apache Spark for real-time Twitter data](https://doi.org/10.12694/scpe.v24i4.2343), 2023.
6. Karsi vd., [Assessing naive Bayes and support vector machine performance in sentiment classification on a big data platform](https://doi.org/10.11591/ijai.v10.i4.pp990-996), 2021.
7. Meng vd., [MLlib: Machine Learning in Apache Spark](https://jmlr.org/papers/v17/15-237.html), 2016.
8. [Apache Spark ML Pipeline API](https://spark.apache.org/docs/3.5.3/ml-pipeline.html), [öznitelikler](https://spark.apache.org/docs/3.5.3/ml-features.html), [hiperparametre optimizasyonu](https://spark.apache.org/docs/3.5.3/ml-tuning.html).
9. [Keras Model Training API](https://keras.io/api/models/model_training_apis/), [EarlyStopping](https://keras.io/api/callbacks/early_stopping/).

---

**Aslı Şemşimoğlu — Afyon Kocatepe Üniversitesi, Bilgisayar Mühendisliği Tezli Yüksek Lisans**
