"""Grup 2FA - FET445 ortak veri, bölme, ön işleme ve değerlendirme modülü.

İki üye de YALNIZCA bu modüldeki fonksiyonları kullanır; böylece veri temeli ve
değerlendirme protokolü birebir aynıdır. Veriden bir şey "öğrenen" her adım
(eksik oranı eşiği, aykırı değer sınırı, nadir kategori birleştirme, ölçekleme,
kodlama, öznitelik seçimi) Pipeline içinde yalnızca eğitim katında fit edilir.
"""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
import time
import warnings
from pathlib import Path

import joblib
from joblib import parallel_backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, ParameterGrid, RandomizedSearchCV,
                                     StratifiedGroupKFold, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------- yollar ve sabitler
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "diabetes_130_raw.csv"
SPLIT_PATH = ROOT / "data" / "splits" / "split_indices.npz"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
FAST_N_TRAIN = 8000  # hızlı modda kullanılan eğitim alt örneği

MEMBERS = {
    "FaresOjel": {"name": "Fares Ojel", "id": "22040301096",
                  "selection": "Filtre: ANOVA F (SelectKBest)"},
    "AbdullahSamman": {"name": "Abdullah Samman", "id": "22040301110",
                       "selection": "Gömülü: L1 Lojistik Regresyon (SelectFromModel)"},
}

SCORING = {"pr_auc": "average_precision", "f1": "f1", "roc_auc": "roc_auc",
           "bal_acc": "balanced_accuracy", "recall": "recall"}
METRIC_LABELS = {"pr_auc": "PR-AUC (birincil)", "f1": "F1 (pozitif sınıf)",
                 "roc_auc": "ROC-AUC", "bal_acc": "Balanced Accuracy",
                 "recall": "Recall (pozitif)"}
PRIMARY = "pr_auc"

# Ölüm veya hospis ile taburcu: bu hastaların yeniden yatışı tanım gereği beklenemez.
# Kodlar UCI IDS_mapping.csv dosyasına göredir.
EXPIRED_HOSPICE_IDS = [11, 13, 14, 19, 20, 21]
EXCLUDE_EXPIRED_HOSPICE = True

DRUG_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
    "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]
NUMERIC_RAW = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]
ID_COLS = ["encounter_id", "patient_nbr"]
TARGET_COL = "readmitted"
REQUIRED_COLUMNS = ID_COLS + [
    "race", "gender", "age", "weight", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3",
    "max_glu_serum", "A1Cresult", "change", "diabetesMed", TARGET_COL,
] + NUMERIC_RAW + DRUG_COLS


# --------------------------------------------------------------------------- veri yükleme
def load_raw(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Ham CSV'yi okur ve sütunları doğrular.

    '?' ve boş metin eksik sayılır. max_glu_serum / A1Cresult içindeki 'None'
    "test yapılmadı" demektir; eksik değil, ayrı bir kategoridir.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Ham veri bulunamadı: {path}\nREADME'deki 'Verinin edinilmesi' adımını izleyin.")
    df = pd.read_csv(path, keep_default_na=False, na_values=["?", ""], low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV'de beklenen sütunlar yok: {missing}")
    extra = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    if extra:
        warnings.warn(f"Beklenmeyen ek sütunlar modele alınmayacak: {extra}")
        df = df.drop(columns=extra)
    # Bazı CSV kopyalarında 'None' boş bırakılmış olabilir.
    for col in ["max_glu_serum", "A1Cresult"]:
        df[col] = df[col].fillna("None")
    return df


def make_target(df: pd.DataFrame) -> pd.Series:
    return (df[TARGET_COL].astype(str).str.strip() == "<30").astype(int).rename("target")


def population_mask(df: pd.DataFrame) -> np.ndarray:
    """Modelleme popülasyonu: hedeften bağımsız, alan bilgisine dayalı satır filtresi."""
    if not EXCLUDE_EXPIRED_HOSPICE:
        return np.ones(len(df), dtype=bool)
    return (~df["discharge_disposition_id"].isin(EXPIRED_HOSPICE_IDS)).to_numpy()


def data_fingerprint(df: pd.DataFrame) -> str:
    """Satır sırasına duyarlı parmak izi (satır sonu biçiminden etkilenmez)."""
    values = df["encounter_id"].to_numpy(dtype=np.int64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def create_split(df: pd.DataFrame, path: Path = SPLIT_PATH) -> None:
    """Tek ortak katmanlı %80/%20 bölmeyi üretir. Dosya varsa doğrular, değiştirmez."""
    if Path(path).exists():
        load_split(df, path)
        print(f"Bölme dosyası zaten var ve veriyle uyumlu: {Path(path).relative_to(ROOT)}")
        return
    y = make_target(df)
    eligible = np.flatnonzero(population_mask(df))
    train_idx, test_idx = train_test_split(
        eligible, test_size=TEST_SIZE, stratify=y.iloc[eligible], random_state=RANDOM_STATE)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, train_idx=np.sort(train_idx), test_idx=np.sort(test_idx),
                        random_state=RANDOM_STATE, fingerprint=data_fingerprint(df),
                        exclude_expired_hospice=EXCLUDE_EXPIRED_HOSPICE)
    print(f"Bölme kaydedildi: {Path(path).relative_to(ROOT)}")


def load_split(df: pd.DataFrame, path: Path = SPLIT_PATH):
    if not Path(path).exists():
        raise FileNotFoundError("split_indices.npz yok. Önce 01_Ortak_Veri_Analizi notebook'unu çalıştırın.")
    with np.load(path, allow_pickle=False) as z:
        if str(z["fingerprint"]) != data_fingerprint(df):
            raise ValueError("Bölme dosyası bu CSV ile uyuşmuyor (satırlar farklı veya sırası değişmiş).")
        if bool(z["exclude_expired_hospice"]) != EXCLUDE_EXPIRED_HOSPICE:
            raise ValueError("Popülasyon filtresi ayarı bölme dosyasındakinden farklı.")
        return z["train_idx"], z["test_idx"]


def load_train_test(fast_mode: bool = False):
    """X_train, X_test, y_train, y_test, groups_train, groups_test döndürür.

    FAST_MODE yalnızca kodu denemek içindir: gerçek test kümesine HİÇ dokunmaz;
    "test" yerine eğitim kümesinden ayrılan bir parça kullanılır.
    """
    df = load_raw()
    y = make_target(df)
    train_idx, test_idx = load_split(df)
    if fast_mode:
        small, rest = train_test_split(train_idx, train_size=FAST_N_TRAIN,
                                       stratify=y.iloc[train_idx], random_state=RANDOM_STATE)
        holdout, _ = train_test_split(rest, train_size=FAST_N_TRAIN // 4,
                                      stratify=y.iloc[rest], random_state=RANDOM_STATE)
        train_idx, test_idx = np.sort(small), np.sort(holdout)
    X = df.drop(columns=[TARGET_COL] + ID_COLS)
    g = df["patient_nbr"]
    return (X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx],
            g.iloc[train_idx], g.iloc[test_idx])


def get_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


# --------------------------------------------------------------------------- öznitelik mühendisliği
def icd9_group(code) -> str:
    """ICD-9 kodunu Strack ve ark. (2014) çalışmasındaki ana gruplara indirger."""
    if pd.isna(code):
        return "Missing"
    text = str(code).strip()
    if text[:1] in ("V", "E"):
        return "Other"
    try:
        value = float(text)
    except ValueError:
        return "Other"
    major = int(value)
    if major == 250:
        return "Diabetes"
    if 390 <= major <= 459 or major == 785:
        return "Circulatory"
    if 460 <= major <= 519 or major == 786:
        return "Respiratory"
    if 520 <= major <= 579 or major == 787:
        return "Digestive"
    if 580 <= major <= 629 or major == 788:
        return "Genitourinary"
    if 800 <= major <= 999:
        return "Injury"
    if 710 <= major <= 739:
        return "Musculoskeletal"
    if 140 <= major <= 239:
        return "Neoplasms"
    return "Other"


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Ortak temizleme ve türetme. fit() yalnızca kendisine verilen eğitim verisine bakar."""

    def __init__(self, missing_threshold: float = 0.5, clip_quantile: float = 0.995):
        self.missing_threshold = missing_threshold
        self.clip_quantile = clip_quantile

    @staticmethod
    def _derive(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["gender"] = X["gender"].replace("Unknown/Invalid", np.nan)
        X["age"] = pd.to_numeric(X["age"].astype(str).str.extract(r"\[(\d+)-")[0], errors="coerce") + 5
        diag_cols = ["diag_1", "diag_2", "diag_3"]
        X["has_diabetes_diag"] = X[diag_cols].apply(
            lambda s: s.astype("string").str.startswith("250").fillna(False)).any(axis=1).astype(int)
        for col in diag_cols:
            X[col] = X[col].map(icd9_group)
        X["prior_visits_total"] = X[["number_outpatient", "number_emergency", "number_inpatient"]].sum(axis=1)
        drugs = X[DRUG_COLS]
        X["n_diabetes_drugs"] = ((drugs != "No") & drugs.notna()).sum(axis=1)
        X["n_drug_dose_changes"] = drugs.isin(["Up", "Down"]).sum(axis=1)
        X["lab_per_day"] = X["num_lab_procedures"] / X["time_in_hospital"].clip(lower=1)
        for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
            X[col] = X[col].astype(str)
        return X

    def fit(self, X, y=None):
        missing_rate = X.isna().mean()
        self.high_missing_ = sorted(missing_rate[missing_rate > self.missing_threshold].index)
        self.constant_ = sorted(c for c in X.columns if X[c].nunique(dropna=False) <= 1)
        self.drop_ = sorted(set(self.high_missing_) | set(self.constant_))
        derived = self._derive(X)
        self.numeric_ = [c for c in derived.columns
                         if pd.api.types.is_numeric_dtype(derived[c]) and c not in self.drop_]
        self.upper_ = derived[self.numeric_].quantile(self.clip_quantile)
        # Çok seyrek sayımlarda üst sınır 0 çıkarsa sütunu sabitleme.
        maxima = derived[self.numeric_].max()
        self.upper_ = self.upper_.where(self.upper_ > 0, maxima)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        derived = self._derive(X).drop(columns=self.drop_)
        derived[self.numeric_] = derived[self.numeric_].clip(upper=self.upper_, axis=1)
        categorical = [c for c in derived.columns if c not in self.numeric_]
        derived[categorical] = derived[categorical].astype(object).where(derived[categorical].notna(), np.nan)
        return derived


def make_preprocessor() -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005,
                                 sparse_output=False, dtype=np.float32)),
    ])
    columns = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ], verbose_feature_names_out=False)
    return Pipeline([("columns", columns), ("variance", VarianceThreshold())])


def make_pipeline(model, selector="passthrough", memory=None) -> Pipeline:
    return Pipeline([("engineer", FeatureEngineer()), ("preprocess", make_preprocessor()),
                     ("select", selector), ("model", model)], memory=memory)


def encoded_feature_names(fitted: Pipeline) -> np.ndarray:
    names = fitted.named_steps["preprocess"].get_feature_names_out()
    selector = fitted.named_steps["select"]
    if selector != "passthrough":
        names = names[selector.get_support()]
    return names


# --------------------------------------------------------------------------- model tanımları
def model_specs(fast_mode: bool = False) -> dict:
    """İki üye için ortak modeller ve arama uzayları."""
    trees = 40 if fast_mode else 200
    rs = RANDOM_STATE
    return {
        "Dummy (most_frequent)": {"group": "Kukla", "n_iter": 1, "space": {},
            "model": DummyClassifier(strategy="most_frequent")},
        "Dummy (stratified)": {"group": "Kukla", "n_iter": 1, "space": {},
            "model": DummyClassifier(strategy="stratified", random_state=rs)},
        "Logistic Regression": {"group": "Temel", "n_iter": 5,
            "model": LogisticRegression(class_weight="balanced", max_iter=2000, random_state=rs),
            "space": {"model__C": [0.001, 0.01, 0.1, 0.3, 1.0]}},
        "Decision Tree": {"group": "Temel", "n_iter": 8,
            "model": DecisionTreeClassifier(class_weight="balanced", random_state=rs),
            "space": {"model__max_depth": [4, 6, 8, 10],
                      "model__min_samples_leaf": [50, 100, 250, 500]}},
        "Gaussian NB": {"group": "Temel", "n_iter": 4,
            "model": GaussianNB(priors=[0.5, 0.5]),
            "space": {"model__var_smoothing": [1e-9, 1e-3, 1e-2, 1e-1]}},
        "Random Forest": {"group": "Topluluk", "n_iter": 5,
            "model": RandomForestClassifier(n_estimators=trees, class_weight="balanced_subsample",
                                            n_jobs=1, random_state=rs),
            "space": {"model__max_depth": [10, 14, 18],
                      "model__min_samples_leaf": [20, 50, 100],
                      "model__max_features": ["sqrt", 0.15]}},
        "Extra Trees": {"group": "Topluluk", "n_iter": 5,
            "model": ExtraTreesClassifier(n_estimators=trees, class_weight="balanced",
                                          n_jobs=1, random_state=rs),
            "space": {"model__max_depth": [12, 16, 20],
                      "model__min_samples_leaf": [20, 50, 100],
                      "model__max_features": ["sqrt", 0.15, 0.3]}},
        "HistGradientBoosting": {"group": "Topluluk", "n_iter": 8,
            "model": HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                                    random_state=rs),
            "space": {"model__learning_rate": [0.02, 0.05, 0.1],
                      "model__max_iter": [50] if fast_mode else [100, 200, 300],
                      "model__max_leaf_nodes": [7, 15, 31],
                      "model__min_samples_leaf": [50, 100, 200],
                      "model__l2_regularization": [0.0, 1.0, 10.0]}},
    }


# --------------------------------------------------------------------------- arama ve deney
def _search(pipeline, space, n_iter, n_jobs):
    common = dict(scoring=SCORING, refit=False, cv=get_cv(), n_jobs=n_jobs,
                  return_train_score=True, error_score="raise")
    size = len(ParameterGrid(space)) if space else 1
    if size <= n_iter:
        grid = [{k: [v] for k, v in params.items()} for params in ParameterGrid(space)] if space else {}
        return GridSearchCV(pipeline, grid or {}, **common)
    return RandomizedSearchCV(pipeline, space, n_iter=n_iter, random_state=RANDOM_STATE, **common)


def evaluate_configuration(name, spec, selector, X, y, checkpoint_dir, subset, fast_mode=False,
                           n_jobs=-1, cache_dir=None):
    """Bir (model, öznitelik alt kümesi) için ayar + 5 katlı ÇD. Sonuç kontrol noktasına yazılır."""
    n_iter = 2 if (fast_mode and spec["n_iter"] > 2) else spec["n_iter"]
    signature = repr((name, subset, spec["model"].get_params(), spec["space"], n_iter,
                      None if selector == "passthrough" else selector.get_params(),
                      len(X), int(y.sum()), sklearn.__version__, Path(__file__).read_text(encoding="utf-8")))
    signature = re.sub(r" at 0x[0-9a-fA-F]+", "", signature)  # bellek adresleri
    digest = hashlib.md5(signature.encode()).hexdigest()[:12]
    checkpoint = Path(checkpoint_dir) / f"{digest}.joblib"
    if checkpoint.exists():
        print(f"  [kontrol noktasından] {name} | {subset}")
        return joblib.load(checkpoint)

    started = time.perf_counter()
    memory = str(cache_dir) if cache_dir else None
    search = _search(make_pipeline(clone(spec["model"]), selector, memory), spec["space"], n_iter, n_jobs)
    with parallel_backend("threading", n_jobs=n_jobs):
        search.fit(X, y)
    results = search.cv_results_
    best = int(np.nanargmax(results[f"mean_test_{PRIMARY}"]))
    row = {"Model": name, "Grup": spec["group"], "Alt küme": subset,
           "params": results["params"][best]}
    for metric in SCORING:
        row[f"cv_{metric}_mean"] = float(results[f"mean_test_{metric}"][best])
        row[f"cv_{metric}_std"] = float(results[f"std_test_{metric}"][best])
        row[f"train_{metric}"] = float(results[f"mean_train_{metric}"][best])
    row["search_seconds"] = time.perf_counter() - started
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(row, checkpoint)
    print(f"  {name} | {subset}: PR-AUC={row['cv_pr_auc_mean']:.4f}±{row['cv_pr_auc_std']:.4f} "
          f"({row['search_seconds']:.0f} sn)")
    return row


def scores_from_probabilities(y_true, proba, pred) -> dict:
    return {"pr_auc": average_precision_score(y_true, proba),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba),
            "bal_acc": balanced_accuracy_score(y_true, pred),
            "recall": recall_score(y_true, pred, zero_division=0)}


def fit_timed(spec, selector, params, X, y):
    """Önbelleksiz tam eğitim; süre raporlanır."""
    pipeline = make_pipeline(clone(spec["model"]),
                             selector if selector == "passthrough" else clone(selector))
    pipeline.set_params(**params)
    started = time.perf_counter()
    pipeline.fit(X, y)
    return pipeline, time.perf_counter() - started


# --------------------------------------------------------------------------- tablolar ve grafikler
def save_table(frame: pd.DataFrame, path_without_suffix: Path) -> None:
    path = Path(path_without_suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path.with_name(path.name + ".csv"), index=False, encoding="utf-8-sig")
    path.with_name(path.name + ".md").write_text(frame.to_markdown(index=False) + "\n", encoding="utf-8")


def save_figure(fig, path: Path, sentence: str) -> None:
    """Grafiği kaydeder; altına tek cümlelik yorumu yazdırır ve dosyaya ekler."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Yorum: {sentence}\n")
    path.with_suffix(".txt").write_text(sentence + "\n", encoding="utf-8")


def comparison_table(rows: list[dict]) -> pd.DataFrame:
    """Rapor tablosu: her ölçütte en iyi değer '*' ile işaretlenir."""
    table = pd.DataFrame({
        "Model": [r["Model"] for r in rows],
        "Öznitelik alt kümesi (sayı)": [f"{r['Alt küme']} ({r['n_features']})" for r in rows]})
    for metric in ["pr_auc", "f1", "roc_auc", "bal_acc", "recall"]:
        label = METRIC_LABELS[metric]
        cv = [r[f"cv_{metric}_mean"] for r in rows]
        table[f"ÇD {label}"] = [
            f"{v:.4f} ± {r[f'cv_{metric}_std']:.4f}{' *' if np.isclose(v, max(cv)) else ''}"
            for v, r in zip(cv, rows)]
        table[f"Eğitim {label}"] = [f"{r[f'train_{metric}']:.4f}" for r in rows]
        tests = [r.get(f"test_{metric}", np.nan) for r in rows]
        top = np.nanmax(tests)
        table[f"Test {label}"] = ["—" if np.isnan(v) else f"{v:.4f}{' *' if np.isclose(v, top) else ''}"
                                  for v in tests]
    fit = [r["fit_seconds"] for r in rows]
    table["Eğitim süresi (sn)"] = [f"{v:.2f}{' *' if np.isclose(v, min(fit)) else ''}" for v in fit]
    return table


def comparison_comment(rows: list[dict]) -> str:
    real = [r for r in rows if r["Grup"] != "Kukla"]
    dummy = max((r for r in rows if r["Grup"] == "Kukla"), key=lambda r: r["cv_pr_auc_mean"])
    best = max(real, key=lambda r: r["cv_pr_auc_mean"])
    widest = max(real, key=lambda r: r["train_pr_auc"] - r["cv_pr_auc_mean"])
    by_key = {(r["Model"], r["Alt küme"]): r["cv_pr_auc_mean"] for r in real}
    deltas = [by_key[(m, "Seçilmiş")] - by_key[(m, "Tümü")]
              for m, s in by_key if s == "Seçilmiş" and (m, "Tümü") in by_key]
    return (
        f"ÇD PR-AUC'ye göre en iyi yapılandırma {best['Model']} ({best['Alt küme']}, "
        f"{best['n_features']} öznitelik) olup {best['cv_pr_auc_mean']:.4f} ± {best['cv_pr_auc_std']:.4f} değerine ulaştı; "
        f"bu, en iyi kukla modelin ({dummy['cv_pr_auc_mean']:.4f}) {best['cv_pr_auc_mean'] / dummy['cv_pr_auc_mean']:.2f} katıdır. "
        f"Bu modelin eğitim-ÇD PR-AUC farkı {best['train_pr_auc'] - best['cv_pr_auc_mean']:.4f}; en büyük aşırı öğrenme farkı "
        f"{widest['Model']} ({widest['Alt küme']}) modelinde {widest['train_pr_auc'] - widest['cv_pr_auc_mean']:.4f} olarak görüldü. "
        f"Seçilmiş alt küme, tüm özniteliklere göre ÇD PR-AUC'yi modeller ortalamasında {np.mean(deltas):+.4f} değiştirdi.")


# --------------------------------------------------------------------------- üye deneyi (ana akış)
def run_member_experiment(member: str, selector, X_train, X_test, y_train, y_test,
                          groups_train, out_dir: Path, models_dir: Path, fast_mode=False, n_jobs=-1):
    """Tüm modelleri iki öznitelik kümesinde karşılaştırır.

    Test kümesi en sonda, model seçimi ÇD ile dondurulduktan SONRA kullanılır ve
    yalnızca son modeller (her alt kümenin ÇD birincisi + kukla) için puanlanır.
    """
    out_dir, models_dir = Path(out_dir), Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out_dir / "checkpoints"
    cache = tempfile.TemporaryDirectory(prefix="fet445_cache_")
    cache_dir = Path(cache.name)
    specs = model_specs(fast_mode)

    print("1) Hiperparametre ayarı ve 5 katlı ÇD (yalnızca eğitim verisi)")
    rows = []
    for subset, sel in [("Tümü", "passthrough"), ("Seçilmiş", selector)]:
        for name, spec in specs.items():
            if subset == "Seçilmiş" and spec["group"] == "Kukla":
                continue
            rows.append(evaluate_configuration(name, spec, sel, X_train, y_train, checkpoint_dir,
                                               subset, fast_mode, n_jobs, cache_dir))

    cache.cleanup()

    print("\n2) Önbelleksiz tam eğitim (süre ölçümü)")
    fitted = {}
    for row in rows:
        sel = "passthrough" if row["Alt küme"] == "Tümü" else selector
        model, seconds = fit_timed(specs[row["Model"]], sel, row["params"], X_train, y_train)
        row["fit_seconds"] = seconds
        row["n_features"] = len(encoded_feature_names(model))
        fitted[(row["Model"], row["Alt küme"])] = model

    real = [r for r in rows if r["Grup"] != "Kukla"]
    finalists = [max((r for r in real if r["Alt küme"] == s), key=lambda r: r["cv_pr_auc_mean"])
                 for s in ["Tümü", "Seçilmiş"]]
    champion = max(finalists, key=lambda r: r["cv_pr_auc_mean"])
    finalists += [r for r in rows if r["Grup"] == "Kukla"]
    print(f"\n3) ÇD ile dondurulan son model: {champion['Model']} | {champion['Alt küme']}")

    print("4) Test kümesi: yalnızca son modeller, yalnızca burada")
    champion_model = fitted[(champion["Model"], champion["Alt küme"])]
    for row in finalists:
        model = fitted[(row["Model"], row["Alt küme"])]
        proba = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)
        for metric, value in scores_from_probabilities(y_test, proba, pred).items():
            row[f"test_{metric}"] = float(value)
        if row is champion:
            pd.DataFrame({"row_index": X_test.index, "y_true": y_test.to_numpy(),
                          "y_proba": proba, "y_pred": pred}).to_csv(out_dir / "test_predictions.csv", index=False)

    table = comparison_table(rows)
    comment = comparison_comment(rows)
    save_table(table, out_dir / "comparison_table")
    (out_dir / "comparison_comment.txt").write_text(comment + "\n", encoding="utf-8")
    pd.DataFrame([{**r, "params": json.dumps(r["params"], default=str)} for r in rows]).to_csv(
        out_dir / "results_raw.csv", index=False, encoding="utf-8-sig")

    selector_champion = champion["Alt küme"] == "Seçilmiş"
    joblib.dump(champion_model, models_dir / f"{member}_best_model.joblib", compress=3)
    meta = {"member": member, "model": champion["Model"], "subset": champion["Alt küme"],
            "n_features": champion["n_features"], "params": champion["params"],
            "cv_pr_auc": champion["cv_pr_auc_mean"], "fast_mode": fast_mode,
            "sklearn": sklearn.__version__}
    (out_dir / "champion.json").write_text(json.dumps(meta, indent=2, default=str, ensure_ascii=False),
                                           encoding="utf-8")

    sens = patient_sensitivity(specs[champion["Model"]], selector if selector_champion else "passthrough",
                               champion["params"], X_train, y_train, groups_train, champion, n_jobs)
    save_table(sens, out_dir / "patient_leakage_sensitivity")
    return {"rows": rows, "table": table, "comment": comment, "champion": champion,
            "model": champion_model, "sensitivity": sens}


def patient_sensitivity(spec, selector, params, X, y, groups, champion, n_jobs=-1) -> pd.DataFrame:
    """Aynı hastanın farklı katlara düşmesinin etkisi (yalnızca eğitim verisinde)."""
    pipeline = make_pipeline(clone(spec["model"]),
                             selector if selector == "passthrough" else clone(selector))
    pipeline.set_params(**params)
    with parallel_backend("threading", n_jobs=n_jobs):
        grouped = cross_validate(
            pipeline, X, y, groups=groups, scoring=SCORING, n_jobs=n_jobs,
            cv=StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE))
    return pd.DataFrame([{
        "Ölçüt": METRIC_LABELS[m],
        "StratifiedKFold (protokol)": round(champion[f"cv_{m}_mean"], 4),
        "StratifiedGroupKFold (hasta ayrık)": round(float(grouped[f"test_{m}"].mean()), 4),
        "Fark": round(champion[f"cv_{m}_mean"] - float(grouped[f"test_{m}"].mean()), 4),
    } for m in SCORING])


# --------------------------------------------------------------------------- hata, adalet, önem
def analyse_champion(result, X_train, y_train, X_test, y_test, groups_train, groups_test, out_dir: Path):
    """Kaydedilmiş test tahminlerinden hata ve alt grup analizi; önem için ÇD doğrulama katı."""
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    champion, model = result["champion"], result["model"]
    title = f"{champion['Model']} ({champion['Alt küme']})"
    preds = pd.read_csv(out_dir / "test_predictions.csv")
    y_true, proba, pred = preds["y_true"].to_numpy(), preds["y_proba"].to_numpy(), preds["y_pred"].to_numpy()

    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_true, pred, display_labels=["Diğer", "<30 gün"],
                                            cmap="Blues", ax=ax, values_format="d")
    ax.set(title=f"Karmaşıklık matrisi - {title}", xlabel="Tahmin edilen sınıf", ylabel="Gerçek sınıf")
    save_figure(fig, fig_dir / "confusion_matrix.png",
                f"Model {tp + fn} erken yatışın {tp} tanesini yakalayıp {fn} tanesini kaçırırken {fp} yanlış alarm "
                "üretti; bu nedenle çıktı tek başına karar değil, takip önceliklendirmesi olarak kullanılmalıdır.")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    PrecisionRecallDisplay.from_predictions(y_true, proba, name=title, ax=ax)
    ax.axhline(y_true.mean(), ls="--", c="gray", label=f"Rastgele ({y_true.mean():.3f})")
    ax.set(title="Precision-Recall eğrisi (test)", xlabel="Recall (0-1)", ylabel="Precision (0-1)")
    ax.legend()
    save_figure(fig, fig_dir / "pr_curve.png",
                f"PR-AUC {average_precision_score(y_true, proba):.3f}, rastgele düzey {y_true.mean():.3f}; "
                "eşik seçimi klinik ekibin kaldırabileceği yanlış alarm sayısına göre yapılmalıdır.")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    RocCurveDisplay.from_predictions(y_true, proba, name=title, ax=ax, plot_chance_level=True)
    ax.set(title="ROC eğrisi (test)", xlabel="Yanlış pozitif oranı (0-1)", ylabel="Doğru pozitif oranı (0-1)")
    save_figure(fig, fig_dir / "roc_curve.png",
                f"ROC-AUC {roc_auc_score(y_true, proba):.3f} sınırlı bir sıralama gücünü gösterir ve dengesiz veride "
                "PR-AUC ile birlikte okunmalıdır.")

    # Hata profili
    X_eval = X_test.loc[preds["row_index"]]
    kind = np.select([(y_true == 1) & (pred == 1), (y_true == 0) & (pred == 1), (y_true == 1) & (pred == 0)],
                     ["TP", "FP", "FN"], "TN")
    profile = []
    for label in ["TP", "FP", "FN", "TN"]:
        part = X_eval[kind == label]
        row = {"Grup": label, "Sayı": len(part)}
        if len(part):
            row.update({f"Ort. {c}": round(float(part[c].mean()), 2) for c in NUMERIC_RAW})
            for c in ["age", "discharge_disposition_id", "insulin"]:
                row[f"En sık {c}"] = part[c].mode().iat[0]
        profile.append(row)
    save_table(pd.DataFrame(profile), out_dir / "error_profile")

    # Alt grup (adalet) analizi
    groups = []
    for attribute in ["race", "gender", "age"]:
        values = X_eval[attribute].fillna("Bilinmiyor").to_numpy()
        for value in sorted(pd.unique(values)):
            mask = values == value
            positives = int(y_true[mask].sum())
            row = {"Öznitelik": attribute, "Alt grup": value, "n": int(mask.sum()), "Pozitif": positives,
                   "Pozitif oranı": round(float(y_true[mask].mean()), 4)}
            if positives >= 20 and positives < mask.sum():
                s = scores_from_probabilities(y_true[mask], proba[mask], pred[mask])
                row.update({"Recall": round(s["recall"], 4), "PR-AUC": round(s["pr_auc"], 4),
                            "ROC-AUC": round(s["roc_auc"], 4), "F1": round(s["f1"], 4),
                            "Precision": round(precision_score(y_true[mask], pred[mask], zero_division=0), 4),
                            "Not": ""})
            else:
                row["Not"] = "20'den az pozitif: ölçüt hesaplanmadı"
            groups.append(row)
    fairness = pd.DataFrame(groups)
    save_table(fairness, out_dir / "subgroup_fairness")
    for attribute in ["race", "gender", "age"]:
        part = fairness[fairness["Öznitelik"] == attribute].dropna(subset=["Recall"]) if "Recall" in fairness else fairness.iloc[:0]
        if part.empty:
            continue
        fig, ax = plt.subplots(figsize=(9, 4.5))
        part.set_index("Alt grup")[["Recall", "PR-AUC", "ROC-AUC", "F1"]].plot.bar(ax=ax)
        ax.set(title=f"Alt grup performansı: {attribute}", xlabel=attribute, ylabel="Skor (0-1)", ylim=(0, 1))
        ax.legend(loc="upper right", ncol=4)
        save_figure(fig, fig_dir / f"fairness_{attribute}.png",
                    f"{attribute} alt gruplarında recall {part['Recall'].min():.3f} ile {part['Recall'].max():.3f} arasında "
                    "değişiyor; küçük gruplardaki farklar belirsizdir ve dağıtımdan önce ayrıca doğrulanmalıdır.")

    # Hasta çakışmasına göre test skorları
    seen = groups_test.loc[preds["row_index"]].isin(set(groups_train)).to_numpy()
    overlap = []
    for label, mask in [("Hastası eğitimde de var", seen), ("Hastası yalnızca testte", ~seen)]:
        if y_true[mask].sum() > 0:
            s = scores_from_probabilities(y_true[mask], proba[mask], pred[mask])
            overlap.append({"Test alt kümesi": label, "n": int(mask.sum()),
                            "Pozitif oranı": round(float(y_true[mask].mean()), 4),
                            **{METRIC_LABELS[k]: round(v, 4) for k, v in s.items()}})
    save_table(pd.DataFrame(overlap), out_dir / "test_by_patient_overlap")

    # Permütasyon önemi: test kullanılmaz; ilk ÇD katında eğit, doğrulama katında ölç.
    fit_idx, val_idx = next(get_cv().split(X_train, y_train))
    fold_model = clone(model).fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
    imp = permutation_importance(fold_model, X_train.iloc[val_idx], y_train.iloc[val_idx],
                                 scoring="average_precision", n_repeats=3, random_state=RANDOM_STATE, n_jobs=1)
    importance = pd.DataFrame({"Ham öznitelik": X_train.columns, "PR-AUC düşüşü (ort.)": imp.importances_mean,
                               "ss": imp.importances_std}).sort_values("PR-AUC düşüşü (ort.)", ascending=False)
    save_table(importance.round(5), out_dir / "feature_importance")
    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["Ham öznitelik"], top["PR-AUC düşüşü (ort.)"], xerr=top["ss"])
    ax.set(title=f"Permütasyon önemi - {title}", xlabel="PR-AUC düşüşü (birim: skor puanı)", ylabel="Ham öznitelik")
    save_figure(fig, fig_dir / "feature_importance.png",
                f"Doğrulama katında en etkili ham öznitelik {importance.iloc[0, 0]}; bu ilişki öngörücüdür, "
                "nedensel olarak yorumlanmamalıdır.")
    return {"fairness": fairness, "importance": importance, "profile": pd.DataFrame(profile)}


# --------------------------------------------------------------------------- ekip çıktıları
def build_team_outputs(results_dir: Path) -> bool:
    """İki üyenin sonuçları hazırsa ekip tablosunu, en iyi model klasörünü ve rapor notlarını üretir."""
    results_dir = Path(results_dir)
    ready = [m for m in MEMBERS if (results_dir / m / "feature_importance.csv").exists()
             and (results_dir / m / "champion.json").exists()]
    if len(ready) < len(MEMBERS):
        print(f"Ekip tablosu için iki üyenin de çalışması gerekir. Hazır olan: {ready}")
        return False
    champions = {m: json.loads((results_dir / m / "champion.json").read_text(encoding="utf-8")) for m in MEMBERS}
    best_member = max(champions, key=lambda m: champions[m]["cv_pr_auc"])
    best = champions[best_member]

    rows = []
    for member, info in MEMBERS.items():
        raw = pd.read_csv(results_dir / member / "results_raw.csv", encoding="utf-8-sig")
        for _, r in raw.iterrows():
            row = {"Üye": info["name"],
                   "Öznitelik seçim yolu": "Referans: tüm öznitelikler" if r["Alt küme"] == "Tümü" else info["selection"],
                   "Model": r["Model"], "Öznitelik sayısı": int(r["n_features"])}
            for m in SCORING:
                row[f"ÇD {METRIC_LABELS[m]}"] = f"{r[f'cv_{m}_mean']:.4f} ± {r[f'cv_{m}_std']:.4f}"
                value = r.get(f"test_{m}", np.nan)
                row[f"Test {METRIC_LABELS[m]}"] = "—" if pd.isna(value) else f"{value:.4f}"
            row["Eğitim süresi (sn)"] = round(float(r["fit_seconds"]), 2)
            row["Genel en iyi"] = "★" if (member == best_member and r["Model"] == best["model"]
                                          and r["Alt küme"] == best["subset"]) else ""
            rows.append(row)
    save_table(pd.DataFrame(rows), results_dir / "team_comparison")

    why = (f"Genel en iyi kombinasyon: {MEMBERS[best_member]['name']} - {best['model']} "
           f"({best['subset']}, {best['n_features']} öznitelik). Seçim yalnızca birincil ölçüt olan ÇD PR-AUC "
           f"({best['cv_pr_auc']:.4f}) ile yapılmış, test skoru seçimde kullanılmamıştır. Sıradaki yapılandırmalarla "
           "fark ÇD standart sapmasından küçükse pratik olarak eşdeğer kabul edilmelidir.")
    with (results_dir / "team_comparison.md").open("a", encoding="utf-8") as handle:
        handle.write("\n" + why + "\n")

    target = results_dir / "best_model"
    (target / "figures").mkdir(parents=True, exist_ok=True)
    source = results_dir / best_member
    for pattern in ["feature_importance.*", "error_profile.*", "subgroup_fairness.*", "test_by_patient_overlap.*",
                    "patient_leakage_sensitivity.*", "test_predictions.csv", "champion.json", "figures/*"]:
        for file in source.glob(pattern):
            (target / file.relative_to(source)).write_bytes(file.read_bytes())

    raw = pd.concat([pd.read_csv(results_dir / m / "results_raw.csv", encoding="utf-8-sig").assign(member=m)
                     for m in MEMBERS], ignore_index=True)
    real = raw[raw["Grup"] != "Kukla"]
    worst = real.loc[real["cv_pr_auc_mean"].idxmin()]
    pivot = real.pivot_table(index=["member", "Model"], columns="Alt küme", values="cv_pr_auc_mean")
    delta = (pivot["Seçilmiş"] - pivot["Tümü"]).groupby("member").mean()
    sens = pd.read_csv(target / "patient_leakage_sensitivity.csv", encoding="utf-8-sig")
    pr = sens[sens["Ölçüt"] == METRIC_LABELS["pr_auc"]].iloc[0]
    notes = [
        "# Rapor notları (kod bulgularından otomatik üretildi)", "", "## En iyi kombinasyon", f"- {why}", "",
        "## İşe yaramayan / beklenenden zayıf denemeler",
        f"- En düşük ÇD PR-AUC (kukla hariç): {worst['Model']} / {worst['Alt küme']} = {worst['cv_pr_auc_mean']:.4f}.",
    ] + [f"- {MEMBERS[m]['name']} seçilmiş alt kümesi, tüm özniteliklere göre ortalama ÇD PR-AUC farkı: {d:+.4f} "
         f"({'pratikte fark yok' if abs(d) < 0.001 else 'kayıp' if d < 0 else 'küçük kazanç' if d < 0.005 else 'kazanç'})." for m, d in delta.items()] + [
        "", "## Veri sınırlılıkları",
        "- Veriler 1999-2008 ve ABD hastanelerine ait; güncel veya başka bir ülkedeki uygulamaya genellenemez.",
        "- Protokol satır bazlı bölme kullanır; aynı hasta eğitim ve testte bulunabilir.",
        f"- Hasta ayrık ÇD duyarlılık analizi: PR-AUC {pr['StratifiedKFold (protokol)']:.4f} -> "
        f"{pr['StratifiedGroupKFold (hasta ayrık)']:.4f} (fark {pr['Fark']:+.4f}).",
        "- Ölüm/hospis ile taburcu edilen kayıtlar popülasyondan çıkarılmıştır.",
        "- weight ağırlıklı olarak eksiktir; medical_specialty ve payer_code eksikleri 'Missing' kategorisidir.",
        "- ICD-9 kodlarının ana gruplara indirgenmesi klinik ayrıntı kaybettirir.",
        "- class_weight='balanced' nedeniyle predict_proba değerleri kalibre risk olasılığı değildir.",
        "- Hiperparametre ayarı ve ÇD raporu aynı katlarda yapıldı (iç içe ÇD değil); ÇD skorları hafif iyimser olabilir.",
    ]
    (results_dir / "report_notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(why)
    return True
