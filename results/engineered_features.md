| Dönüşüm                    | Açıklama                                                                 |
|:---------------------------|:-------------------------------------------------------------------------|
| diag_1..3 -> ICD-9 grubu   | 700'den fazla kodu 10 klinik gruba indirger (Strack ve ark.)             |
| age -> aralık orta noktası | Sıralı bilgiyi korur                                                     |
| has_diabetes_diag          | Üç tanıdan biri 250.xx ise 1                                             |
| prior_visits_total         | Ayaktan + acil + yatış başvuruları                                       |
| n_diabetes_drugs           | Kullanılan diyabet ilacı sayısı                                          |
| n_drug_dose_changes        | Dozu Up/Down olan ilaç sayısı                                            |
| lab_per_day                | num_lab_procedures / time_in_hospital                                    |
| Aykırı değer politikası    | Satır silinmez; sayısal değerler eğitim katının %99,5 sınırında kırpılır |
| Nadir kategori             | Eğitim katında %0,5'ten seyrek olanlar 'infrequent' altında birleşir     |
