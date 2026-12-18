# EMA 6/18 - Veri Madenciliği Ders Uygulaması

Bu paket, 200 simülasyon işlemi üzerinde korelasyon, karar ağacı,
Random Forest ve K-Means uygulamasını yeniden üretir. Broker bağlantısı,
canlı işlem veya özel erişim bilgisi içermez.

## Önce neye bakmalı?

1. PDF raporunu okuyun. İstatistiklerin yöntemleri ve sınırları açıklanır.
2. `sonuclar/islem-ozellik-veriseti.csv`: 200 işlem ve girişte bilinen özellikler.
3. `sonuclar/test-tahminleri.csv`: 68 test işleminin gerçek ve tahmin sınıfları.
4. `calisma.py`: hesaplamaların tamamı; `rapor.py`: PDF üretimi.

## Çalıştırma

Python 3.13 ile test edilmiştir. Paket klasöründe terminal açın:

```powershell
python -m pip install -r requirements.txt
$env:LOKY_MAX_CPU_COUNT='4'
python calisma.py
```

Sonuçlar `sonuclar/` ve `grafikler/` altına yazılır. `LOKY_MAX_CPU_COUNT`
eski Windows wmic bulunamadığında çekirdek sayısı uyarısını önler; model
parametrelerini değiştirmez. Ana hesaplama için PDF oluşturmak gerekmez.
PDF üretimi ayrıca PyMuPDF ve Pillow gerektirir; `rapor.py` Windows Arial
fontlarını kullanır, PDF'yi çalışma dizinindeki `output/pdf/` altına yazar.

## Veri kaynağı

`veri/islem_defteri.json`, önceki araştırmanın tek sabit
`full-r050-rr1.5-sl2.json` EMA6/18 V2 simülasyon defterinin kopyasıdır.
M5 ve H1 dosyaları aynı araştırmanın altı ürünlü yerel fiyat arşivinden
alınmıştır. Simülasyon defteri bu ders çalışmasında yeniden üretilmez;
girdi olarak incelenir. Sonuçlar gerçek broker işlemleri gibi sunulmaz.
Bu nedenle paketin yeniden üretim kapsamı veri hazırlama, veri madenciliği,
tahminler, şekiller ve rapordaki hesaplamalardır.

Tek sabit senaryo: başlangıç 2.950,99 USD, nominal risk %0,5,
SL2ATR/TP3ATR, BE1,1R, emir ömrü 8 M5 mum. Dönem 23 Kasım-4 Aralık 2026.
Birden çok parametre senaryosu bağımsız işlem gibi çoğaltılmamıştır.
Fiyat özellikleri girişten önce kapanmış mumlardan hesaplanır.
Eğitim 132, test 68 kayıttır; 1 Aralık 2026 00:00 TSİ kronolojik sınırdır.
Sonuç JSON'u paket sürümleri, kaynak SHA-256 özetleri ve sızıntı kontrollerini içerir.

## Sonuçları yorumlama

- Hedef 1: net PnL > 0; hedef 0: net PnL <= 0. Kazançsız sıfırı da içerir.
- Testte karar ağacı AUC 0,615; Random Forest AUC 0,502.
- Filtre tablosu mevcut işlemlerden seçimdir, yeni portföy backtesti değildir.
- Kaynak simülasyonun fiyat, maliyet ve gerçekleşme varsayımları devralınır;
  bu çalışma bunları bağımsız broker kayıtlarıyla doğrulamaz.
- Önceden araştırılmış kısa dönem kullanılır; yeni ve tamamen kör ileri test değildir.
- rapor.html, rapor metni ve tablolarının düzenlenebilir kopyasıdır;
  baskı için şekilleri de içeren PDF esas alınmalıdır.

## Yöntem kaynakları (17 Aralık 2026)

- https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split
- https://scikit-learn.org/stable/modules/ensemble.html#random-forests-and-other-randomized-tree-ensembles
- https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics
- https://scikit-learn.org/stable/modules/permutation_importance.html
- https://scikit-learn.org/stable/modules/clustering.html#k-means

Kişisel hesap veya ana strateji dosyası değiştirilmemiştir.
