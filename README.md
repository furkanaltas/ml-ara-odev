# Müşteri Churn Tahmini - Makine Öğrenmesi Ara Ödevi

## Amaç

Bu proje, müşteri ayrılma (churn) tahmini üzerine küçük ve anlaşılır bir sınıflandırma akışı kurmayı amaçlamaktadır. Veri oluşturma, ön işleme, öznitelik üretimi, train/validation/test bölme, model eğitimi ve sınıflandırma metrikleriyle değerlendirme adımları tek bir Python dosyasında uygulanmıştır.

## Veri Seti

Veri seti Python içinde numpy ile sentetik olarak üretilmiştir (2000 satır).

Ham feature'lar: `yas`, `gelir`, `abonelik_suresi_ay`, `odeme_gecikme_sayisi_ay`, `aylik_kullanim_saati`, `sozlesme_tipi`, `sehir`

Hedef değişken: `churn` (0 = müşteri kalır, 1 = müşteri ayrılır). Churn değeri, feature'lardan hesaplanan bir olasılığa göre binomial dağılımla üretilmiştir, bu sayede gerçek dünyadaki belirsizlik/gürültü kısmen simüle edilmiştir.

## Kurulum

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
python churn_tahmini.py
```

Script çalıştığında sırasıyla şunları yapar ve konsola yazdırır: veri seti inceleme çıktıları, eksik değer kontrolü, kategorik değişken encode işlemi, üretilen öznitelikler, train/validation/test boyutları, üç modelin validation karşılaştırması, seçilen modelin test sonuçları (confusion matrix, accuracy, precision, recall, F1-score) ve son bir yorum bloğu.

## Sonuç Yorumu

Validation setinde Logistic Regression ve Random Forest eşit performans gösterdi (0.665), KNN biraz geride kaldı (0.645). Bu nedenle daha basit ve
yorumlanabilir olan Logistic Regression test değerlendirmesi için seçildi.

Test setinde 0.71 accuracy, 0.65 precision, 0.49 recall, 0.56 F1-score elde edildi. Recall'un düşük kalması, gerçekte churn olacak müşterilerin bir kısmının model tarafından kaçırıldığını gösteriyor.

Üç modelin birbirine yakın ve orta-iyi seviyede performans göstermesinin temel nedeni, churn etiketinin binomial dağılımla üretilmiş olmasıdır. Bu, orta risk skoruna sahip müşterilerde gerçek sonucun kısmen rastgele belirlenmesine yol açar ve modelin öğrenebileceği sinyali doğal olarak sınırlar - gerçek dünya churn verilerinde de benzer bir belirsizlik mevcuttur.

## Dosyalar

- `churn_tahmini.py` - ana Python dosyası
- `requirements.txt` - gerekli kütüphaneler
- `README.md` - bu dosya
