# Kredi başvurularında onay tahmini

Kredi skoru ve kredi tutarının yıllık gelire oranı, başvuruları ayırt etmeye yeter mi? Bu soruyu 1.000 sentetik başvuruda lojistik regresyon ve tek gizli katmanlı bir sinir ağıyla inceledim.

[Canli-Demo.html](Canli-Demo.html) dosyasını indirip tarayıcıda açın. **Örnekleri çalıştır** düğmesi altı test kaydını gösterir. Kendi CSV dosyanız için [örnek başlıkları](demo_girdi.csv) kullanın. Tahminler tarayıcıda hesaplanır. Python ve internet gerekmez.

## Aynı 150 başvuruda dört deney

| Model | Girdiler | Doğruluk | Makro F1 | MCC | Doğru ret |
|---|---|---:|---:|---:|---:|
| Lojistik regresyon | İki | %74,0 | 0,524 | 0,187 | 5/41 |
| Sinir ağı | İki | %74,7 | 0,529 | 0,219 | 5/41 |
| Lojistik regresyon | Geniş | %90,0 | 0,867 | 0,740 | 30/41 |
| Sinir ağı | Geniş | %90,7 | 0,883 | 0,765 | 34/41 |

Geniş kümede dokuz başvuru alanı ve kredi/gelir oranı var. Kategoriler ayrı sütunlara açılınca 15 sayısal giriş oluşuyor. Her iki model de ek bilgilerle 24 doğru tahmin kazandı. Geniş sinir ağı lojistik regresyona göre dört ret daha buldu, üç onayı daha kaçırdı.

[On farklı bölmede](bolme_kontrol.csv) ortalama makro F1 geniş lojistik regresyonda 0,849 ve geniş sinir ağında 0,881 oldu. Bu bölmeler örtüşüyor. Sonuçlar yalnız sentetik etiketlerin sınıflandırılmasını ölçüyor. Gerçek kredi kararları için kullanılamaz.

## Yeniden çalıştırma

[Amineipad, Loan Approval Dataset](https://www.kaggle.com/datasets/amineipad/loan-approval-dataset) sayfasından loanapproval.csv dosyasını indirip egitim.py ile aynı dizine koyun. Kullanılan dosyanın SHA-256 değeri sonuclar.json içinde. Python 3.12, CPU ve PyTorch ile test edildi.

```sh
python -m pip install -r requirements.txt
python egitim.py
python kontrol.py
python demo_olustur.py
```

- egitim.py sınıf oranlarını koruyarak 700 eğitim, 150 doğrulama ve 150 test kaydı ayırır. Başvuru kimliği ve hedef girdilere dahil edilmez. Ölçekler eğitimden öğrenilir. Dosya adlarındaki 9, ham alan sayısıdır.
- Ağ 15 giriş, 16 ReLU nöronu ve bir logit kullanır. Parametreler sıfırdan öğrenilir. Kayıp BCEWithLogitsLoss, güncelleme Adam, öğrenme hızı 0,015 ve ağırlık cezası 0,001. Doğrulama kaybı 45 tur iyileşmeyince en iyi ağırlıklar geri yüklenir. Karar eşiği 0,50.
- kontrol.py metrikleri scikit-learn ile denetler. Bölme tohumlarını 42–51 arasında değiştirir, ağ başlangıcını sabit tutar. [Ana test tahminleri](test_tahminleri.csv) ve [kayıp eğrisi](egitim_egrisi.csv) 42 numaralı bölmeye aittir.
- demo_olustur.py geniş ağın ağırlıklarını, ölçekleri ve örnekleri HTML dosyasına gömer. İsteğe bağlı olarak Node.js ile `node demo_kontrol.cjs` komutu altı örneği ve hatalı dosya girişlerini sınar.

## Neden 16 nöron?

[Altı farklı genişlikte 60 eğitim](Gizli-Noron-Deneyi.md) sonucunda 64 nöron en yüksek ortalama doğrulama makro F1’ini verdi. [16 ve 64 nöronun ek testinde](Test-16-64.md) aynı 10 başlangıçta ortalama test makro F1’i sırasıyla 0,877 ve 0,871 oldu. Başlangıç 42 ile iki ağ da 136 doğru tahmin yaptı. Demoda 273 parametreli 16 nöronlu ağı korudum. Test kayıtları daha önce incelendiği için bu sonuç bağımsız bir doğrulama sayılmaz.

Aynı dizinde önce `python noron_deneyi.py`, ardından `python test_64.py` çalıştırın. [20 koşunun sonuçları](test_16_64.csv) ve [başlangıç 42 için tahminler](tahmin_16_64.csv) ayrı dosyalarda. Bu deneylerde veri bölmesi sabit, ağırlık başlangıçları değişiyor.
