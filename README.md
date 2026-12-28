# fet445-2fa-diabetes-readmission
 
[Türkçe](#türkçe) | [English](#english)
 
---
 
## Türkçe
 
### Diyabet hastalarında 30 gün içinde hastaneye yeniden yatış tahmini
Veri Madenciliği (FET445) Final Projesi, Dr. Yıldız Karadayı. **Grup 2FA**
 
| Üye | Öğrenci no | Notebook | Öznitelik seçimi |
|---|---|---|---|
| Fares Ojel | 22040301096 | `notebooks/FaresOjel_22040301096_2FA_FET445_1.ipynb` | Filtre: ANOVA F |
| Abdullah Samman | 22040301110 | `notebooks/AbdullahSamman_22040301110_2FA_FET445_1.ipynb` | Gömülü: L1 lojistik regresyon |
 
**Sunum videosu (YouTube):** https://www.youtube.com/watch?v=25c5HnIzH9w  
**GitHub:** https://github.com/fares-ojel/fet445-2fa-diabetes-readmission
 
### Araştırma sorusu
Bir yatış kaydındaki bilgilerle hastanın 30 gün içinde yeniden yatacağı (`readmitted == '<30'` → 1, diğerleri → 0) ne ölçüde tahmin edilebilir; hangi model ve öznitelik seçimi yolu en iyisidir?
 
### Veri seti
- Diabetes 130-US Hospitals for Years 1999-2008 (UCI, CC BY 4.0): 101.766 satır, 50 sütun; bir satır bir yatıştır.
- Ölüm/hospis taburculukları çıkarıldıktan sonra 99.343 satır; pozitif oranı %11,39.
- **Verinin edinilmesi:** ham dosya `data/diabetes_130_raw.csv` yolundadır. Yoksa [figshare](https://figshare.com/articles/dataset/Diabetes_130-US_hospitals_for_years_1999-2008_Data_Set_Raw/25429204?file=45110029) üzerinden indirip bu adla kaydedin.
 
### Klasör yapısı
```text
data/       ham veri ve sabit train/test indeksleri (splits/)
src/        ortak veri hazırlama ve değerlendirme modülü
notebooks/  ortak veri analizi (01) ve üye defterleri
models/     kaydedilen en iyi modeller
results/    tablolar, grafikler, ekip karşılaştırması
```
 
### Kurulum ve çalıştırma
Python 3.12 veya 3.13:
```bash
pip install -r requirements.txt jupyter
jupyter lab
```
Google Colab (CPU yeterlidir): proje klasörüne geçip `!pip install -r requirements.txt` çalıştırın.
 
**Çalıştırma sırası:**
1. `01_Ortak_Veri_Analizi_Ve_Split_FET445.ipynb`
2. `FaresOjel_22040301096_2FA_FET445_1.ipynb`
3. `AbdullahSamman_22040301110_2FA_FET445_1.ipynb`
 
Ekip tablosu iki üye defteri de tamamlandığında oluşur.
 
### Sonuçların yeniden üretilmesi
- `random_state = 42`, katmanlı %80/%20 bölme, 5 katlı çapraz doğrulama (ÇD).
- Ön işleme ve öznitelik seçimi `Pipeline` içinde yalnızca eğitim katında öğrenilir.
- Tam çalıştırmada yalnızca model araması Colab CPU'da üye başına yaklaşık 3 saat sürmüştür. Ara sonuçlar kontrol noktalarına yazılır; kesilen çalışma kaldığı yerden devam eder.
- Hızlı kod denemesi için `FAST_MODE=1` ortam değişkenini ayarlayın (sonuçlar `results/quick/` altına yazılır).
 
### Temel sonuçlar
Birincil ölçüt PR-AUC (rastgele düzey 0,114).
 
| Model | ÇD PR-AUC | Test PR-AUC |
|---|---|---|
| Extra Trees, tüm öznitelikler (en iyi) | 0,2287 ± 0,0093 | 0,2405 |
| Extra Trees, ANOVA F (80 öznitelik) | 0,2262 | 0,2352 |
| Extra Trees, L1 (106 öznitelik) | 0,2269 | 0,2343 |
 
Öznitelik seçimi performansı artırmamıştır. Ayrıntılar `results/team_comparison.md` dosyasındadır.
 
### Sınırlılıklar
Veriler eskidir ve yalnızca ABD'ye aittir. Aynı hasta eğitim ve testte bulunabilir. Model olasılıkları kalibre değildir; klinik karar için tek başına kullanılmamalıdır.
 
### Katkılar
- **Fares Ojel:** filtre tabanlı öznitelik seçimi deneyleri, ortak veri analizi ve rapor.
- **Abdullah Samman:** gömülü öznitelik seçimi deneyleri, ortak veri analizi ve rapor.
 
---
 
## English
 
### Predicting 30-day hospital readmission of diabetic patients
Data Mining (FET445) Final Project, Dr. Yıldız Karadayı. **Group 2FA**
 
| Member | Student ID | Notebook | Feature selection |
|---|---|---|---|
| Fares Ojel | 22040301096 | `notebooks/FaresOjel_22040301096_2FA_FET445_1.ipynb` | Filter: ANOVA F |
| Abdullah Samman | 22040301110 | `notebooks/AbdullahSamman_22040301110_2FA_FET445_1.ipynb` | Embedded: L1 logistic regression |
 
**Presentation video (YouTube):** https://www.youtube.com/watch?v=25c5HnIzH9w  
**GitHub:** https://github.com/fares-ojel/fet445-2fa-diabetes-readmission
 
### Research question
How well can we predict, from a single encounter record, that a patient will be readmitted within 30 days (`readmitted == '<30'` → 1, otherwise 0), and which model and feature selection path works best?
 
### Dataset
- Diabetes 130-US Hospitals for Years 1999-2008 (UCI, CC BY 4.0): 101,766 rows, 50 columns; one row is one hospital encounter.
- 99,343 rows remain after removing expired/hospice discharges; positive rate 11.39%.
- **Getting the data:** the raw file is at `data/diabetes_130_raw.csv`. If missing, download it from [figshare](https://figshare.com/articles/dataset/Diabetes_130-US_hospitals_for_years_1999-2008_Data_Set_Raw/25429204?file=45110029) and save it under that name.
 
### Folder structure
```text
data/       raw data and fixed train/test indices (splits/)
src/        shared preprocessing and evaluation module
notebooks/  shared data analysis (01) and member notebooks
models/     saved best models
results/    tables, figures, team comparison
```
 
### Setup and run
Python 3.12 or 3.13:
```bash
pip install -r requirements.txt jupyter
jupyter lab
```
Google Colab (CPU is enough): change to the project folder and run `!pip install -r requirements.txt`.
 
**Run order:**
1. `01_Ortak_Veri_Analizi_Ve_Split_FET445.ipynb`
2. `FaresOjel_22040301096_2FA_FET445_1.ipynb`
3. `AbdullahSamman_22040301110_2FA_FET445_1.ipynb`
 
The team table is created once both member notebooks have finished.
 
### Reproducing the results
- `random_state = 42`, stratified 80/20 split, 5-fold cross-validation (CV).
- Preprocessing and feature selection are learned inside a `Pipeline`, on training folds only.
- In the full run, the model search alone took about 3 hours per member on Colab CPU. Intermediate results are checkpointed, so an interrupted run resumes where it stopped.
- For a quick code check, set the environment variable `FAST_MODE=1` (output goes to `results/quick/`).
 
### Main results
Primary metric: PR-AUC (random baseline 0.114).
 
| Model | CV PR-AUC | Test PR-AUC |
|---|---|---|
| Extra Trees, all features (best) | 0.2287 ± 0.0093 | 0.2405 |
| Extra Trees, ANOVA F (80 features) | 0.2262 | 0.2352 |
| Extra Trees, L1 (106 features) | 0.2269 | 0.2343 |
 
Feature selection did not improve performance. See `results/team_comparison.md` for details.
 
### Limitations
The data is old and from the US only. The same patient may appear in both training and test sets. Model probabilities are not calibrated and should not be used alone for clinical decisions.
 
### Contributions
- **Fares Ojel:** filter-based feature selection experiments, shared data analysis and report.
- **Abdullah Samman:** embedded feature selection experiments, shared data analysis and report.
 
---
 
## References
[1] J. Clore, K. Cios, J. DeShazo, and B. Strack, "Diabetes 130-US Hospitals for Years 1999-2008," UCI Machine Learning Repository, 2014, doi: 10.24432/C5230J.
 
[2] B. Strack et al., "Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records," *BioMed Res. Int.*, vol. 2014, Art. no. 781670, 2014, doi: 10.1155/2014/781670.
 
[3] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825-2830, 2011.
 