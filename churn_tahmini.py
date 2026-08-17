"""
Amaç:
    - Müşteri ayrılma (churn) tahmini için sınıflandırma modeli geliştirmek
    - Veri ön işleme, öznitelik üretimi, model eğitimi ve karşılaştırmalı değerlendirme adımlarını tek bir akışta uygulamak

Veri seti:
    - Python içinde numpy ile sentetik olarak üretildi
    - 2000 satır, 7 ham feature: yas, gelir, abonelik_suresi_ay, odeme_gecikme_sayisi_ay, aylik_kullanim_saati, sozlesme_tipi, sehir
    - Hedef değişken: churn (0 = müşteri kalır, 1 = müşteri ayrılır)
    - churn, feature'lardan hesaplanan bir olasılığa göre binomial dağılımla üretildi (gerçekçi belirsizlik/gürültü içermesi için)

Plan/Program:
    1. Veri setinin oluşturulması ve incelenmesi
    2. Eksik değer kontrolü ve doldurulması
    3. Kategorik değişkenlerin One-Hot Encoding ile sayısala çevrilmesi
    4. Öznitelik üretimi (yillik_gelir, kullanim_yogunlugu, yuksek_riskli_musteri)
    5. Train/validation/test ayrımı (stratify ile)
    6. Ölçekleme (StandardScaler, sadece sayısal sütunlara)
    7. Model eğitimi: Logistic Regression, KNN, Random Forest
    8. Validation seti üzerinde model karşılaştırması
    9. Seçilen modelin test setinde değerlendirilmesi (accuracy, precision, recall, F1-score, confusion matrix)
    10. Sonuç yorumu

Kurulumlar
pip install pandas numpy scikit-learn
"""

# 1. Veri setinin oluşturulması ve incelenmesi
import pandas as pd
import numpy as np
np.random.seed(42)

yas = np.random.normal(40,15,2000).round().astype(int)
yas = np.clip(yas,18,None) 

gelir = np.random.normal(55000,5000,2000).round().astype(int)
gelir = np.clip(gelir,30000,None) # Asgari Ücrete yakın

abonelik_suresi_ay = np.random.randint(1,48,2000)
odeme_gecikme_sayisi_ay = np.random.poisson(2,2000)

aylik_kullanim_saati = np.random.normal(20,10,2000).round().astype(int)
aylik_kullanim_saati = np.clip(aylik_kullanim_saati, 0, None) # Negatif değerleri önleme

sozlesme_tipi = np.random.choice(["Aylık","Yıllık"],2000,p=[0.4,0.6])
sehir = np.random.choice(["Istanbul", "Ankara", "Izmir", "Bursa", "Antalya"],2000,p=[0.35, 0.20, 0.20, 0.15, 0.10])

df = pd.DataFrame({
    "yas": yas,
    "gelir": gelir,
    "abonelik_suresi_ay": abonelik_suresi_ay,
    "odeme_gecikme_sayisi_ay": odeme_gecikme_sayisi_ay,
    "aylik_kullanim_saati": aylik_kullanim_saati,
    "sozlesme_tipi": sozlesme_tipi,
    "sehir": sehir
})

#churn hesabı için olasılıklandırma
olasilik = 0.05 # Bias değeri
olasilik = olasilik + np.where(yas<30, 0.1,0)
olasilik = olasilik + np.where(gelir<35000, 0.1,0)
olasilik = olasilik + np.where(abonelik_suresi_ay<12, 0.35,0)
olasilik = olasilik + np.where(odeme_gecikme_sayisi_ay>3, 0.35,0)
olasilik = olasilik + np.where(aylik_kullanim_saati<12, 0.1,0)
olasilik = olasilik + np.where(sozlesme_tipi == "Aylık", 0.3 ,0)
olasilik = olasilik + np.where(sehir=="Istanbul", 0.1,0)

olasilik = np.clip(olasilik,0,1)

#churn üretimi
churn = np.random.binomial(1,olasilik)
df["churn"] = churn

#her bir feature için rastgele 10 ile 20 arasında Null değeri döndürüyor.
feature_sutunlari = ["yas", "gelir", "abonelik_suresi_ay", "odeme_gecikme_sayisi_ay", "aylik_kullanim_saati", "sozlesme_tipi", "sehir"]

for sutun in feature_sutunlari:
    sayi = np.random.randint(10, 21)  # 10-21 arası 
    nan_indexler = np.random.choice(df.index, size=sayi, replace=False)
    df.loc[nan_indexler, sutun] = np.nan

# 2. Eksik değer kontrolü ve doldurulması
print(f"Eksik değer sayısı: \n{df.isna().sum()}")

df["yas"] = df["yas"].fillna(df["yas"].median())
df["gelir"] = df["gelir"].fillna(df["gelir"].median())
df["abonelik_suresi_ay"] = df["abonelik_suresi_ay"].fillna(df["abonelik_suresi_ay"].median())
df["odeme_gecikme_sayisi_ay"] = df["odeme_gecikme_sayisi_ay"].fillna(df["odeme_gecikme_sayisi_ay"].median())
df["aylik_kullanim_saati"] = df["aylik_kullanim_saati"].fillna(df["aylik_kullanim_saati"].median())

sozlesme_nan_maskesi = df["sozlesme_tipi"].isna()
df.loc[sozlesme_nan_maskesi,"sozlesme_tipi"] = np.random.choice(["Aylık","Yıllık"],sozlesme_nan_maskesi.sum(),p=[0.4,0.6])

sehir_nan_maskesi = df["sehir"].isna()
df.loc[sehir_nan_maskesi, "sehir"] = np.random.choice(["Istanbul", "Ankara", "Izmir", "Bursa", "Antalya"],
                                                      sehir_nan_maskesi.sum(),p=[0.35, 0.20, 0.20, 0.15, 0.10])

print(df.isna().sum())

# 3. Kategorik değişkenlerin One-Hot Encoding ile sayısala çevrilmesi
df = pd.get_dummies(df,columns=["sehir","sozlesme_tipi"],drop_first=True,dtype=int)
print(df.head())

#4. Öznitelik üretimi (yillik_gelir, kullanim_yogunlugu, yuksek_riskli_musteri)
df["yillik_gelir"] = df["gelir"]*12
df["kullanim_yogunlugu"] = df["aylik_kullanim_saati"] / df["abonelik_suresi_ay"]
df["yuksek_riskli_musteri"] = ((df["odeme_gecikme_sayisi_ay"]>3) & (df["abonelik_suresi_ay"]<12)).astype(int)

# 5. Train/validation/test ayrımı
from sklearn.model_selection import train_test_split
X = df.drop("churn",axis=1)
y = df["churn"]

# train ve val+test ayırmak için temp değerine ayırma
X_train, X_temp, y_train, y_temp = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
# val ve test değerlerini ayırma
X_val, X_test, y_val, y_test = train_test_split(X_temp,y_temp,test_size=0.5,random_state=42,stratify=y_temp)

print(f"Train boyutu: {X_train.shape[0]}")
print(f"Validation boyutu: {X_val.shape[0]}")
print(f"Test boyutu: {X_test.shape[0]}")

#6. Ölçekleme
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
print(df.info())
sayisal_ozellikler = ["yas", "gelir", "abonelik_suresi_ay", "odeme_gecikme_sayisi_ay", 
                      "aylik_kullanim_saati", "yillik_gelir", "kullanim_yogunlugu"]

X_train_scaled = X_train.copy()
X_val_scaled = X_val.copy()
X_test_scaled = X_test.copy()

X_train_scaled[sayisal_ozellikler] = scaler.fit_transform(X_train[sayisal_ozellikler])
X_val_scaled[sayisal_ozellikler] = scaler.transform(X_val[sayisal_ozellikler])
X_test_scaled[sayisal_ozellikler] = scaler.transform(X_test[sayisal_ozellikler])

# 7. Model eğitimi (Logistic Regression, KNN, Random Forest)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

log_reg = LogisticRegression(random_state=42)
knn = KNeighborsClassifier(n_neighbors=5)
rf = RandomForestClassifier(random_state=42)

# eğitme
log_reg.fit(X_train_scaled,y_train)
knn.fit(X_train_scaled,y_train)
rf.fit(X_train_scaled,y_train)

# validation ile tahmin
log_reg_pred = log_reg.predict(X_val_scaled)
knn_pred = knn.predict(X_val_scaled)
rf_pred = rf.predict(X_val_scaled)

# 8. Validation seti üzerinde model karşılaştırması
print(f"Logistic Regression val accuracy: {accuracy_score(y_val, log_reg_pred)}")
print(f"KNN val accuracy: {accuracy_score(y_val, knn_pred)}")
print(f"Random Forest val accuracy: {accuracy_score(y_val, rf_pred)}")

"""
Logistic Regression val accuracy: 0.665
KNN val accuracy: 0.645
Random Forest val accuracy: 0.665
"""

# 9. Seçilen modelin test setinde değerlendirilmesi 
from sklearn.metrics import confusion_matrix, precision_score, f1_score, recall_score

#sçilen model Logistic Regression
log_final_pred = log_reg.predict(X_test_scaled)
print(f"Confusion Matrix: \n {confusion_matrix(y_test,log_final_pred)}")

print(f"Accuracy: {accuracy_score(y_test,log_final_pred)}")
print(f"Precision Score: {precision_score(y_test,log_final_pred)}")
print(f"Recall Score: {recall_score(y_test,log_final_pred)}")
print(f"F1 Score: {f1_score(y_test,log_final_pred)}")

"""
Confusion Matrix: 
 [[105  20]
 [ 38  37]]
Accuracy: 0.71
Precision Score: 0.6491228070175439
F1 Score: 0.5606060606060606
Recall Score: 0.49333333333333335
"""

# 10. Yorum
"""
Validation sonuçlarına göre Logistic Regression ve Random Forest eşit performans gösterdi (0.665), 
KNN biraz geride kaldı (0.645). LR ve RF arasında eşitlik olduğu için, daha basit ve yorumlanabilir 
olan Logistic Regression test seti değerlendirmesi için seçildi.

Test setinde Logistic Regression 0.71 accuracy, 0.65 precision, 0.49 recall, 0.56 F1-score elde etti.
Recall'un precision'a göre düşük kalması, gerçekte churn olacak müşterilerin önemli bir kısmının 
(38 müşteri) model tarafından kaçırıldığını gösteriyor - churn tahmininde bu tür kayıplar iş açısından
maliyetli olabilir (kaybedilecek müşteriye önlem alınamaması gibi).

Üç modelin birbirine yakın ve orta-iyi seviyede performans göstermesinin temel nedeni, churn etiketinin
binomial dağılımla (olasılıksal) üretilmiş olması. Bu, orta seviye risk skoruna sahip müşterilerde 
gerçek sonucun kısmen rastgele belirlenmesine yol açıyor ve modelin öğrenebileceği sinyali doğal olarak
sınırlıyor - gerçek dünya churn verilerinde de benzer bir belirsizlik mevcuttur.
"""
