"""데이터 처리와 모델링. 화면 코드는 app_final.py."""
import io

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, ParameterGrid,
                                     StratifiedGroupKFold)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

NUM = ["SiO2 Under SiN depo THK", "SiO2 Under SiN CMP THK", "etch RF reflect power",
       "ashing time", "pre clean chemical flow rate", "PRE PC", "PRE THK AVG",
       "Chuck center temp", "Chamber pressure", "Precursor flow rate", "RF Power",
       "RF reflect Power Max", "Main process time"]
CAT = ["Chamber", "Precursor"]
REQUIRED = ["LOT", "WF"] + NUM + CAT + ["POST THK AVG", "POST PC"]
TARGETS = {"Depo_THK": "추가 증착량 (Å)", "Particle": "Particle 증가량"}


def read_csv(data):
    try:
        return pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(data), encoding="cp949")


def prepare(raw, dropna=True, dedup=True, clip=True):
    missing = [c for c in REQUIRED if c not in raw]
    if missing:
        raise ValueError("필수 열이 없습니다: " + ", ".join(missing))
    d = raw.copy()
    if dedup:
        d = d.drop_duplicates()
    if dropna:
        d = d.dropna(subset=REQUIRED)
    elif d[REQUIRED].isna().any().any():
        raise ValueError("필수 열에 결측치가 있습니다. '결측 행 제거'를 켜세요.")
    d = d.reset_index(drop=True)
    d["Depo_THK"] = d["POST THK AVG"] - d["PRE THK AVG"]
    d["Particle"] = d["POST PC"] - d["PRE PC"]
    if clip:
        d["Particle"] = d["Particle"].clip(lower=0)
    return d


def split_lots(d):
    """같은 LOT는 학습/시험 한쪽에만 들어갑니다."""
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    return next(split.split(d, groups=d["LOT"]))


def make_X(d, columns=None):
    X = pd.get_dummies(d[NUM + CAT], columns=CAT, dtype=int)
    return X if columns is None else X.reindex(columns=columns, fill_value=0)


def stat_limits(d, train_idx, target, k):
    s = d[target].iloc[train_idx]
    low, high = s.mean() - k * s.std(), s.mean() + k * s.std()
    return (None, float(high)) if target == "Particle" else (float(low), float(high))


def out_of_spec(values, limits):
    low, high = limits
    out = pd.Series(False, index=values.index)
    if low is not None:
        out |= values < low
    if high is not None:
        out |= values > high
    return out.astype(int)


def capability(d, feature, low=None, high=None):
    """Cp/Cpk는 LOT 내 pooled σ, Ppk는 전체 σ."""
    mu, overall = d[feature].mean(), d[feature].std()
    g = d.groupby("LOT")[feature].agg(["size", "var"]).dropna()
    dof = (g["size"] - 1).sum()
    within = np.sqrt(((g["size"] - 1) * g["var"]).sum() / dof) if dof > 0 else np.nan

    def index(sigma):
        sides = []
        if high is not None:
            sides.append((high - mu) / (3 * sigma))
        if low is not None:
            sides.append((mu - low) / (3 * sigma))
        return min(sides) if sides and sigma > 0 else np.nan

    cp = (high - low) / (6 * within) if low is not None and high is not None and within > 0 else np.nan
    out = out_of_spec(d[feature], (low, high))
    return {"항목": feature, "평균": mu, "LOT 내 σ": within, "전체 σ": overall,
            "Cp": cp, "Cpk": index(within), "Ppk": index(overall), "이탈률 (%)": out.mean() * 100}


# ---------- 분류 (FDC) ----------
def classifiers(weight):
    cw = {0: 1, 1: weight}
    return {
        "LogisticRegression": (LogisticRegression(max_iter=1000, C=0.5, class_weight=cw, random_state=42), {}),
        "KNN": (KNeighborsClassifier(), {}),
        "RandomForest": (RandomForestClassifier(n_estimators=100, class_weight=cw, random_state=42, n_jobs=2),
                         {"max_depth": [4, 8, None], "min_samples_leaf": [2, 10]}),
        "XGBoost": (XGBClassifier(scale_pos_weight=weight, eval_metric="logloss", random_state=42, n_jobs=2),
                    {"max_depth": [2, 4], "min_child_weight": [1, 5]}),
        "LightGBM": (LGBMClassifier(class_weight=cw, n_estimators=100, learning_rate=0.05, num_leaves=15,
                                    min_child_samples=10, random_state=42, verbosity=-1, n_jobs=2),
                     {"num_leaves": [7, 15], "min_child_samples": [10, 20]}),
    }


def undersample(y):
    rng = np.random.default_rng(42)
    zero, one = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    n = min(len(zero), len(one))
    return np.concatenate([rng.choice(zero, n, replace=False), rng.choice(one, n, replace=False)])


def fit_cls(estimator, params, X, y, balance):
    pipe = make_pipeline(StandardScaler(), estimator.__class__(**{**estimator.get_params(), **params}))
    if balance:
        keep = undersample(y.to_numpy())
        X, y = X.iloc[keep], y.iloc[keep]
    return pipe.fit(X, y)


def train_fdc(d, y, balance=False, tune=False):
    tr, te = split_lots(d)
    X = make_X(d)
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    lots = d["LOT"].iloc[tr]
    if ytr.sum() < 5 or (ytr == 0).sum() < 5:
        raise ValueError("학습 데이터의 정상 또는 이상 Wafer가 5장 미만입니다. 판정 기준을 조정하세요.")
    weight = 1.0 if balance else float((ytr == 0).sum() / (ytr == 1).sum())
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(Xtr, ytr, lots))
    rows, models = [], {}
    for name, (estimator, grid) in classifiers(weight).items():
        best = None
        for params in ParameterGrid(grid if tune and grid else {}):
            oof, scores = np.zeros(len(ytr)), []
            for a, b in folds:
                pipe = fit_cls(estimator, params, Xtr.iloc[a], ytr.iloc[a], balance)
                oof[b] = pipe.predict_proba(Xtr.iloc[b])[:, 1]
                scores.append(f1_score(ytr.iloc[b], oof[b] >= 0.5, zero_division=0))
            if best is None or np.mean(scores) > best[0]:
                best = (np.mean(scores), np.std(scores), params, oof)
        cv_mean, cv_std, params, oof = best
        pipe = fit_cls(estimator, params, Xtr, ytr, balance)
        prob = pipe.predict_proba(Xte)[:, 1]
        pred = (prob >= 0.5).astype(int)
        train_f1 = f1_score(ytr, pipe.predict(Xtr), zero_division=0)
        rows.append({"모델": name, "CV F1": cv_mean, "CV F1 표준편차": cv_std, "Train F1": train_f1,
                     "Test F1": f1_score(yte, pred, zero_division=0),
                     "Test Recall": recall_score(yte, pred, zero_division=0),
                     "Test Precision": precision_score(yte, pred, zero_division=0),
                     "Train-CV 차이": train_f1 - cv_mean})
        models[name] = {"pipe": pipe, "prob": prob, "oof": oof, "params": params}
    table = pd.DataFrame(rows).sort_values("CV F1", ascending=False, kind="stable").reset_index(drop=True)
    return {"table": table, "models": models, "best": table.loc[0, "모델"], "columns": list(X.columns),
            "y_train": ytr.to_numpy(), "y_test": yte.to_numpy(), "test_idx": te}


# ---------- 회귀 (VM) ----------
def regressors():
    return {
        "LinearRegression": LinearRegression(), "Ridge": Ridge(alpha=10.0), "Lasso": Lasso(alpha=1.0),
        "ElasticNet": ElasticNet(alpha=1.0, l1_ratio=0.5),
        "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=5,
                                              random_state=42, n_jobs=2),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42, n_jobs=2),
        "LightGBM": LGBMRegressor(n_estimators=100, learning_rate=0.05, num_leaves=15,
                                  min_child_samples=10, random_state=42, verbosity=-1, n_jobs=2),
    }


def train_vm(d, target):
    tr, te = split_lots(d)
    X, y = make_X(d), d[target]
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    folds = list(GroupKFold(5).split(Xtr, ytr, d["LOT"].iloc[tr]))
    rows, models = [], {}
    for name, estimator in regressors().items():
        oof = np.zeros(len(ytr))
        for a, b in folds:
            pipe = make_pipeline(StandardScaler(), estimator).fit(Xtr.iloc[a], ytr.iloc[a])
            oof[b] = pipe.predict(Xtr.iloc[b])
        pipe = make_pipeline(StandardScaler(), estimator).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        rows.append({"모델": name, "CV R²": r2_score(ytr, oof), "CV MAE": mean_absolute_error(ytr, oof),
                     "Train R²": r2_score(ytr, pipe.predict(Xtr)), "Test R²": r2_score(yte, pred),
                     "Test MAE": mean_absolute_error(yte, pred),
                     "Test RMSE": np.sqrt(mean_squared_error(yte, pred))})
        models[name] = {"pipe": pipe, "pred": pred}
    table = pd.DataFrame(rows).sort_values("CV R²", ascending=False, kind="stable").reset_index(drop=True)
    return {"table": table, "models": models, "best": table.loc[0, "모델"], "columns": list(X.columns),
            "y_test": yte.to_numpy(), "test_idx": te}


def importance(d, result, name, y, scoring):
    idx = result["test_idx"]
    raw = d[NUM + CAT].iloc[idx]

    # 원본 열 단위로 섞도록 더미 변환을 estimator 안에 둡니다.
    class Wrapped:
        def __init__(self, pipe):
            self.pipe = pipe
            self.classes_ = getattr(pipe, "classes_", None)
            self._estimator_type = "classifier" if scoring == "f1" else "regressor"

        def fit(self, *_):
            return self

        def predict(self, frame):
            return self.pipe.predict(make_X(frame, result["columns"]))

    model = Wrapped(result["models"][name]["pipe"])
    if scoring == "f1":
        score = lambda m, a, b: f1_score(b, m.predict(a), zero_division=0)
    else:
        score = lambda m, a, b: -mean_absolute_error(b, m.predict(a))
    imp = permutation_importance(model, raw, y, scoring=score, n_repeats=5, random_state=42)
    return (pd.DataFrame({"인자": raw.columns, "중요도": imp.importances_mean})
            .sort_values("중요도", ascending=False))


# ---------- 엔지니어링 요약 ----------
RECIPE = ["Chuck center temp", "Chamber pressure", "Precursor flow rate", "RF Power", "Main process time"]
ACTIONS = {
    "Main process time": "Recipe 시간 설정값 확인, 증착률(시간 대비 두께) 점검",
    "RF Power": "RF 설정값, 발생기와 정합기(Matcher) 점검",
    "Precursor flow rate": "MFC 설정값과 실제 유량 교정",
    "Chamber pressure": "압력계와 Throttle valve 점검",
    "Chuck center temp": "Heater, 온도 센서 점검",
    "pre clean chemical flow rate": "세정액 MFC/LFM 교정, 유량 상하한 인터락",
    "PRE PC": "투입 전 Particle 검사 기준 강화, 전공정과 FOUP 점검",
    "ashing time": "Ashing 시간 미달 인터락, 잔류물 확인",
    "RF reflect Power Max": "RF 정합 상태, Chamber 부품과 Arcing 점검",
    "PRE THK AVG": "전공정 막 두께와 입고 상태 확인",
}


def standard_recipe(d):
    """Precursor별 최빈 설정값을 기준 Recipe로 봅니다."""
    mode = d.groupby("Precursor")[RECIPE].agg(lambda s: s.mode().iloc[0])
    off = pd.DataFrame({f: d[f] != d["Precursor"].map(mode[f]) for f in RECIPE})
    return ~off.any(axis=1), off, mode


def findings(d, labels):
    """이상률이 전체의 2배 이상인 조건을 찾습니다. 연관성이며 원인 확정은 아닙니다."""
    normal = (labels["Depo_THK"] == 0) & (labels["Particle"] == 0)
    _, off, _ = standard_recipe(d)
    conditions = [(f, "기준 Recipe와 다름", off[f]) for f in RECIPE]
    for f in ["pre clean chemical flow rate", "ashing time", "RF reflect Power Max", "PRE PC", "PRE THK AVG"]:
        low, high = d.loc[normal, f].quantile([0.005, 0.995])
        conditions += [(f, f"{low:,.1f} 미만", d[f] < low), (f, f"{high:,.1f} 초과", d[f] > high)]
    tables, covered = {}, {}
    for t in TARGETS:
        y, rows, union = labels[t], [], pd.Series(False, index=d.index)
        base = y.mean()
        for feature, text, mask in conditions:
            n, hit = int(mask.sum()), int(y[mask].sum())
            if n >= 5 and hit >= 5 and hit / n >= 2 * base:
                union |= mask
                rows.append({"확인된 조건": f"{feature} {text}", "해당 Wafer": n, "그중 이상": hit,
                             "이상률 (%)": hit / n * 100, "전체 이상 중 (%)": hit / y.sum() * 100,
                             "권장 점검": ACTIONS[feature]})
        columns = ["확인된 조건", "해당 Wafer", "그중 이상", "이상률 (%)", "전체 이상 중 (%)", "권장 점검"]
        tables[t] = pd.DataFrame(rows, columns=columns).sort_values("전체 이상 중 (%)", ascending=False)
        covered[t] = (int(y[union].sum()), int(y.sum()))
    return tables, covered


def chamber_summary(d, label):
    std, _, _ = standard_recipe(d)
    rows = []
    for ch, idx in d.groupby("Chamber").groups.items():
        s = std.loc[idx]
        rows.append({"Chamber": ch, "Wafer": len(idx), "전체 이상률 (%)": label.loc[idx].mean() * 100,
                     "변경 Recipe 비중 (%)": (1 - s.mean()) * 100,
                     "기준 Recipe 이상률 (%)": label.loc[idx][s].mean() * 100 if s.any() else np.nan})
    return pd.DataFrame(rows)
