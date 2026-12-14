# Gizli katmanda kaç nöron olmalı?

[Deney kodunu](noron_deneyi.py) ana dizinde python noron_deneyi.py komutuyla çalıştırabilirsiniz. Ana deneyle aynı 700 eğitim ve 150 doğrulama kaydını kullandım. Bölme tohumu 42. Her genişlikte başlangıç tohumlarını 42–51 arasında değiştirdim. Eşik 0,50 ve erken durdurma ölçütü doğrulama kaybı. Sıralama ölçütü 10 başlangıçtaki ortalama doğrulama makro F1 puanı.

| Nöron | Parametre | Doğruluk | Makro F1 ± SS | MCC | Eğitim kaybı | Doğrulama kaybı |
|---:|---:|---:|---:|---:|---:|---:|
|4|69|%86,2|0,817 ± 0,020|0,636|0,212|0,304|
|8|137|%85,7|0,810 ± 0,012|0,623|0,220|0,304|
|16|273|%86,8|0,824 ± 0,026|0,652|0,162|0,289|
|32|545|%88,1|0,842 ± 0,026|0,686|0,127|0,276|
|64|1.089|%89,2|0,857 ± 0,018|0,716|0,080|0,268|
|128|2.177|%89,0|0,855 ± 0,013|0,712|0,087|0,263|

64 nöronda en yüksek ortalama F1’i, 128 nöronda en düşük doğrulama kaybını gördüm. İki F1 ortalamasının farkı yaklaşık 0,002. SS, başlangıçlar arasındaki örnek standart sapmasıdır. Eğitim ve doğrulama kaybı arasındaki fark 64 nöronda 0,188’e çıktı. Bu fark aşırı öğrenme açısından izlenmeli. Doğrulama kaybı da genel olarak azaldığı için tek başına aşırı öğrenme kanıtı sayılmaz.

Ana test daha önce incelenmişti. Bu ek deneyde yalnızca eğitim ve doğrulama kayıtlarını kullandım. Aynı doğrulama verisi hem eğitim turunu hem genişliği seçmeye yaradığı için seçilen ağın yeni verideki başarısını ayrıca ölçmek gerekir. Ana karşılaştırma ve demo 16 nöronlu ağı kullanıyor.

[60 eğitim](noron_60.csv) ve [özet](noron_ozet.csv). Kaydedilen kayıplar seçilen turdaki ikili çapraz entropilerdir. gap doğrulama kaybından eğitim kaybının çıkarılmasıyla hesaplanır. epoch seçilen turu, stop son eğitim turunu gösterir.

Sonraki adımda [16 ve 64 nöronu aynı test kayıtlarında karşılaştırdım](Test-16-64.md). Bu ek test, yukarıdaki doğrulama tablosundan ayrı raporlandı.
