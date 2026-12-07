# Haberli aylık tahmin akışı

Mevcut `copper_monthly_orchestrator` ve DAG01–DAG07 görev sırası korunur. DAG06 zaten `src.models.run_monthly_model_update` çalıştırır; yeni akış bu giriş noktasına bağlandı. DAG07 aynı kayıt giriş noktasından haberli modelin kendi metriklerini ve artefaktlarını MLflow'ya gönderir.

1. Arşivde gerçekten yayımlanmış tahminler tamamlanan aylarla değerlendirilir.
2. Güncel yılın günlük LME verisi geçmiş kayıtlar korunarak yenilenir ve önceki girdi yedeklenir.
3. Mining.com indeksi, Şili ve Peru yerel yayınları, Nasdaq şirket haberleri yenilenir. Yeni kontrol noktaları eklenir; eski haberler silinmez. Kaynak hatası nötr haber sayılmaz.
4. İngilizce/İspanyolca finansal ton ve haber olay girdileri güncellenir. On günlük araştırma modeli ayrı çıktı olarak çalışır.
5. Haberli model her ay için 1–10, 11–20 ve 21–ay sonu fiyat ortalamalarını ayrı öğrenir. Her dönem modeli yalnız fiyatı bilinen hedeflerden öğrenir.
6. Model seçimi önceki takvim yılındaki olgunlaşmış H2/H3 hatalarına dayanır. Aynı politika için daha önce çıkarılmış aday tahminler varsa, yeniden oluşturulan tarihsel tahminlerin yerine ilk zamanında yayımlanan aday değerleri kullanılır. Güncel yıl test sonuçları seçime karıştırılmaz.
7. Bilinen günlük fiyatlar korunur. Mevcut dönemin kalan günleri ve sonraki dönemler tahmin edilir. Aylık fiyat, üç dönemin işlem günü ağırlıklı ortalamasıdır. Gelecek işlem günleri hafta içi günleriyle yaklaşık hesaplanır.
8. Üretim CSV sözleşmesiyle 12 satır yazılır. Eski tahminler korunur. Haber girdisi, master, günlük fiyat, kaynak planı, ton modeli ve öğrenilen model sürümleri arşivlenir.
9. Aylık girdi katkıları, yayımlanan fiyatı yeniden oluşturacak şekilde doğrulanır. Gerçekleşen değerlendirmesi tekrar çalışır; DAG07 yeni metrikleri MLflow'ya kaydeder.

Politika: `monthly_news_blocks_ml_v1`. Naive yalnız kıyas modelidir; üretim ağırlığı sıfırdır. Fiyata elle haber primi/iskontosu, fiyat sınırı veya sabit sonraki-ay değeri eklenmez. Bütün ufukların güven etiketi, sınırlı geriye dönük kanıt ve eksik haber arşivi nedeniyle LOW kalır.

## Kullanım

Airflow'da her zamanki gibi `copper_monthly_orchestrator` tetiklenir. Yalnız model adımını manuel çalıştırmak için proje kökünden:

```sh
docker compose exec -T airflow-scheduler python -m src.models.run_monthly_model_update
docker compose exec -T airflow-scheduler python -m src.models.log_production_run_mlflow
```

Operasyonel dosyalar güncelleme öncesinde yedeklenir. Bir adım hata verirse önceki aktif dosyalar geri yüklenir. Hatalı denemelerin arşivleri silinmez; `data/predictions/archive/aborted_issues.json` üzerinden yayımlanmış tahmin değerlendirmesinden ayrılır. Eski ve yeni ISO tarih biçimleri birlikte okunur.

## Çıktılar

- `data/predictions/copper_production_forecast_latest.csv`: etkin aylık H1–H12.
- `data/predictions/copper_production_model_details_latest.csv`: ufuklara göre eğitim satırı ve girdiler.
- `data/predictions/copper_production_metrics_latest.csv`: aylık modelin kendi test metrikleri.
- `data/predictions/production_learning_manifest_latest.json`: politika, kaynak hashleri, seçilen model ve girdi anlık görüntüleri.
- `data/processed/diagnostics/monthly_news/`: aylık geriye dönük tahminler, model dosyası, katkılar ve anlık görüntüler.
- `data/processed/diagnostics/news_history_experiment/`: ayrı on günlük araştırma ve haber gecikme analizi.

Orijinal Lead-Lag Signal Lab bileşeni değiştirilmedi. Haber araştırma sayfası etkin aylık tahmini ve ayrı on günlük modeli açık etiketlerle gösterir. GitHub push ve Streamlit Cloud yayını bu işlemden ayrı kalır.

Haber sayıları toplanan örnekleri gösterir; eksiksiz haber hacmi değildir. Yayın gününden sonraki UTC gününde kullanılabilir sayma kuralı uygulanır. İspanyolca ton eğitimi makine çevirisi finans cümlelerini kullanır. İleriye dönük gerçekleşmeler izlenmeden güvenilir üstünlük iddiası yapılamaz.

Haber yenilemesi her yayıncının son kayıt ayından bugüne kadar eksik ayları da tarar. Uygulamadaki son haber tablosu her araştırma çalışmasında yeniden yazılır.

PortWatch sorguları resmi ArcGIS API'sine POST ile gönderilir. BCRP kaynağı VM ağından engellendiğinde, aynı resmi adresin başka ağdan alınmış yanıtı `data/source/http_snapshots/` altında kullanılabilir. URL ve yanıt SHA256 değerleri doğrulanır; indirme zamanı kaydedilir ve yedi günden eski yanıt reddedilir. Bu dosyalar üretilmiş veya doldurulmuş değer içermez; erişim hatası devam ediyorsa sonraki çalıştırmadan önce yeniden indirilmelidir.

EVDS3 işsizlik serisi `TP.MEA.TOPLAM.TIG08` kodudur: toplam, mevsim etkisinden arındırılmış oran. Kolon adı korunur. EPU kaynağının yayın gecikmesi, en fazla altı aylık gecikmede ancak resmi dosya son 24 saatte indirilmiş ve dosya hash'i doğrulanmışsa WARNING olarak kabul edilir; normal tazelik sınırı üç aydır. Daha eski, değiştirilmiş veya doğrulanmamış yerel dosya yine FAIL verir. Yayınlanmayan aylar boş kalır; kaynak gecikmesi yeni gözlem sayılmaz.
