# Rapor notları (kod bulgularından otomatik üretildi)

## En iyi kombinasyon
- Genel en iyi kombinasyon: Fares Ojel - Extra Trees (Tümü, 177 öznitelik). Seçim yalnızca birincil ölçüt olan ÇD PR-AUC (0.2287) ile yapılmış, test skoru seçimde kullanılmamıştır. Sıradaki yapılandırmalarla fark ÇD standart sapmasından küçükse pratik olarak eşdeğer kabul edilmelidir.

## İşe yaramayan / beklenenden zayıf denemeler
- En düşük ÇD PR-AUC (kukla hariç): Gaussian NB / Tümü = 0.1911.
- Abdullah Samman seçilmiş alt kümesi, tüm özniteliklere göre ortalama ÇD PR-AUC farkı: -0.0006 (pratikte fark yok).
- Fares Ojel seçilmiş alt kümesi, tüm özniteliklere göre ortalama ÇD PR-AUC farkı: -0.0007 (pratikte fark yok).

## Veri sınırlılıkları
- Veriler 1999-2008 ve ABD hastanelerine ait; güncel veya başka bir ülkedeki uygulamaya genellenemez.
- Protokol satır bazlı bölme kullanır; aynı hasta eğitim ve testte bulunabilir.
- Hasta ayrık ÇD duyarlılık analizi: PR-AUC 0.2287 -> 0.2256 (fark +0.0031).
- Ölüm/hospis ile taburcu edilen kayıtlar popülasyondan çıkarılmıştır.
- weight ağırlıklı olarak eksiktir; medical_specialty ve payer_code eksikleri 'Missing' kategorisidir.
- ICD-9 kodlarının ana gruplara indirgenmesi klinik ayrıntı kaybettirir.
- class_weight='balanced' nedeniyle predict_proba değerleri kalibre risk olasılığı değildir.
- Hiperparametre ayarı ve ÇD raporu aynı katlarda yapıldı (iç içe ÇD değil); ÇD skorları hafif iyimser olabilir.
