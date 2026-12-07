"""Модели и оценка качества для ЛР6: деревья решений и ансамбли (вариант 6)."""

import warnings
from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 67  # то же значение, что в src/prepare_data.py
IMBALANCE_THRESHOLD = 3.0  # порог дисбаланса из методички (3:1)
CV_FOLDS = 5
CV_SCORING = ["roc_auc", "f1", "recall"]
CLASS_NAMES = ["класс 0", "класс 1"]
RESULTS_COLUMNS = [
    "Модель",
    "OOB ROC-AUC",
    "CV ROC-AUC",
    "Test ROC-AUC",
    "Test F1",
    "Test Recall (класс меньшинства)",
]

# Четыре дерева для сравнения (Этап 3). Выбор лучшего делаем по CV на train.
TREE_VARIANTS = {
    "Мелкое, gini": {"criterion": "gini", "max_depth": 3},
    "Мелкое, entropy": {"criterion": "entropy", "max_depth": 3},
    "Глубокое, gini": {"criterion": "gini", "min_samples_leaf": 10},
    "Глубокое, entropy": {"criterion": "entropy", "min_samples_leaf": 10},
}
# Справочное дерево без ограничений: показывает, как выглядит переобучение.
UNLIMITED_TREE = {"criterion": "gini", "max_depth": None, "min_samples_leaf": 1}

# Сетки для подбора гиперпараметров ансамблей (Этап 4). Имена с префиксом model__ —
# параметры шага "model" в Pipeline. Базовые значения входят в сетки.
# learning_rate у бустингов не перебираем и оставляем 0.05.
PARAM_GRIDS = {
    "Extra Trees": {
        "model__n_estimators": [100, 300, 500],
        "model__max_depth": [4, 8, None],
    },
    "XGBoost": {
        "model__n_estimators": [100, 300, 500],
        "model__max_depth": [2, 3, 5],
    },
    "CatBoost": {
        "model__iterations": [100, 300, 500],
        "model__depth": [3, 4, 6],
    },
}
TUNING_SCORING = {"roc_auc": "roc_auc", "f1": "f1", "recall": "recall"}
CV_TABLE_COLUMNS = ["CV ROC-AUC", "CV ROC-AUC (std)", "CV F1", "CV Recall"]


def class_ratio(y):
    """Отношение размера большего класса к меньшему (1.0 — классы равны)."""
    counts = y.value_counts()
    return counts.max() / counts.min()


def minority_label(y):
    """Метка класса-меньшинства."""
    return y.value_counts().idxmin()


def build_pipeline(model):
    """Pipeline с теми же именами шагов, что в 01_data_processing.ipynb."""
    return Pipeline([("preprocessing", "passthrough"), ("model", model)])


def make_tree(criterion="gini", max_depth=None, min_samples_leaf=1, class_weight=None):
    """Дерево решений в Pipeline."""
    return build_pipeline(
        DecisionTreeClassifier(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )
    )


def make_extra_trees(n_estimators=300, class_weight=None):
    """Extra Trees с bootstrap, чтобы считать OOB-оценку."""
    from sklearn.ensemble import ExtraTreesClassifier

    return build_pipeline(
        ExtraTreesClassifier(
            n_estimators=n_estimators,
            bootstrap=True,
            oob_score=True,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    )


def make_xgboost(n_estimators=300, learning_rate=0.05, max_depth=3, scale_pos_weight=1.0):
    """XGBoost. Импорт внутри функции: ноутбук с деревом не зависит от xgboost."""
    from xgboost import XGBClassifier

    return build_pipeline(
        XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    )


class CatBoostWrapper(ClassifierMixin, BaseEstimator):
    """Тонкая обёртка CatBoost с протоколом sklearn (Pipeline, cross_validate, clone).

    CatBoost импортируется при обучении, поэтому модуль работает и без него.
    """

    def __init__(self, iterations=300, learning_rate=0.05, depth=4,
                 auto_class_weights=None, random_state=RANDOM_STATE):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.auto_class_weights = auto_class_weights
        self.random_state = random_state

    def fit(self, X, y):
        from catboost import CatBoostClassifier

        self.model_ = CatBoostClassifier(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            auto_class_weights=self.auto_class_weights,
            random_seed=self.random_state,
            verbose=0,
            allow_writing_files=False,
        )
        self.model_.fit(X, y)
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(X)).ravel().astype(int)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    @property
    def feature_importances_(self):
        importances = np.asarray(self.model_.get_feature_importance(), dtype=float)
        return importances / importances.sum()


def make_catboost(iterations=300, learning_rate=0.05, depth=4, auto_class_weights=None):
    """CatBoost в Pipeline (без служебных файлов и вывода в консоль)."""
    return build_pipeline(
        CatBoostWrapper(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            auto_class_weights=auto_class_weights,
        )
    )


def get_models(y_train):
    """Три модели варианта 6. Веса классов включаются, только если дисбаланс > 3:1."""
    weighted = class_ratio(y_train) > IMBALANCE_THRESHOLD
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    return {
        "Extra Trees": make_extra_trees(class_weight="balanced" if weighted else None),
        "XGBoost": make_xgboost(scale_pos_weight=neg_count / pos_count if weighted else 1.0),
        "CatBoost": make_catboost(auto_class_weights="Balanced" if weighted else None),
    }


def fit_models(models, X_train, y_train):
    """Обучить все модели из словаря на train и вернуть тот же словарь."""
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def predict_labels(model, X):
    """Предсказанные метки в виде одномерного целочисленного массива."""
    return np.asarray(model.predict(X)).ravel().astype(int)


def g_mean_score(y_true, y_pred):
    """G-mean = sqrt(recall класса 1 * recall класса 0)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(np.sqrt(tp / (tp + fn) * tn / (tn + fp)))


def score_classifier(model, X, y):
    """Метрики обученной модели; класс 1 считаем положительным."""
    y_pred = predict_labels(model, X)
    y_score = model.predict_proba(X)[:, 1]
    return {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1": f1_score(y, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, y_score),
        "G-mean": g_mean_score(y, y_pred),
    }


def _manual_cv(model, X, y, cv):
    """Запасной вариант кросс-валидации без протокола оценщиков sklearn."""
    rows = []
    for train_idx, valid_idx in cv.split(X, y):
        fold_model = deepcopy(model)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        y_valid = y.iloc[valid_idx]
        y_pred = predict_labels(fold_model, X.iloc[valid_idx])
        y_score = fold_model.predict_proba(X.iloc[valid_idx])[:, 1]
        rows.append(
            {
                "roc_auc": roc_auc_score(y_valid, y_score),
                "f1": f1_score(y_valid, y_pred),
                "recall": recall_score(y_valid, y_pred),
            }
        )
    return pd.DataFrame(rows)


def cross_validate_model(model, X, y):
    """Кросс-валидация cv=5 на train. Возвращает средние значения по фолдам."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    try:
        scores = cross_validate(model, X, y, cv=cv, scoring=CV_SCORING)
        folds = pd.DataFrame({name: scores[f"test_{name}"] for name in CV_SCORING})
        if folds.isna().any().any():
            raise ValueError("cross_validate вернул NaN")
    except (AttributeError, TypeError, ValueError) as error:
        warnings.warn(f"cross_validate не сработал ({error}); считаем фолды вручную")
        folds = _manual_cv(model, X, y, cv)
    return pd.Series(
        {
            "CV ROC-AUC": folds["roc_auc"].mean(),
            "CV ROC-AUC (std)": folds["roc_auc"].std(),
            "CV F1": folds["f1"].mean(),
            "CV Recall": folds["recall"].mean(),
        }
    )


def oob_roc_auc(model, y_train):
    """OOB ROC-AUC обученного Extra Trees (нужны bootstrap=True и oob_score=True)."""
    forest = model.named_steps["model"]
    oob_score = forest.oob_decision_function_[:, 1]
    known = ~np.isnan(oob_score)
    return roc_auc_score(y_train.to_numpy()[known], oob_score[known])


def tree_size(model):
    """Глубина и число листьев обученного дерева из Pipeline."""
    tree = model.named_steps["model"]
    return tree.get_depth(), tree.get_n_leaves()


def select_best_tree(X_train, y_train):
    """Выбрать лучшее из четырёх деревьев по CV на train (test не трогаем).

    Возвращает имя варианта и таблицу CV-метрик. Критерий — CV ROC-AUC,
    при равенстве — CV F1. Функцию вызывают оба ноутбука, поэтому выбор совпадает.
    """
    rows = {
        name: cross_validate_model(make_tree(**params), X_train, y_train)
        for name, params in TREE_VARIANTS.items()
    }
    table = pd.DataFrame(rows).T
    best_name = table.sort_values(["CV ROC-AUC", "CV F1"], ascending=False).index[0]
    return best_name, table


def _format_params(params):
    """Параметры одной комбинации в виде строки без префикса model__."""
    return ", ".join(f"{key.removeprefix('model__')}={value}" for key, value in params.items())


def _search_table(name, search):
    """Таблица всех комбинаций одного GridSearchCV (std считаем с ddof=1, как в cross_validate_model)."""
    results = search.cv_results_
    folds = {
        metric: pd.DataFrame([results[f"split{i}_test_{metric}"] for i in range(CV_FOLDS)]).T
        for metric in TUNING_SCORING
    }
    table = pd.DataFrame(
        {
            "Модель": name,
            "Параметры": [_format_params(params) for params in results["params"]],
            "CV ROC-AUC": folds["roc_auc"].mean(axis=1),
            "CV ROC-AUC (std)": folds["roc_auc"].std(axis=1),
            "CV F1": folds["f1"].mean(axis=1),
            "CV Recall": folds["recall"].mean(axis=1),
        }
    )
    table["Выбрана"] = table.index == search.best_index_
    return table


def tune_model(model, param_grid, X_train, y_train):
    """GridSearchCV по сетке на train: те же фолды, что в cross_validate_model.

    Лучшая комбинация выбирается по среднему CV ROC-AUC и переобучается на всём train
    (refit), test в подборе не участвует. F1 и recall считаем попутно для таблицы.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        model,
        param_grid,
        scoring=TUNING_SCORING,
        refit="roc_auc",
        cv=cv,
        error_score="raise",
    )
    return search.fit(X_train, y_train)


def tune_models(models, X_train, y_train, param_grids=None):
    """Подбор параметров для каждой модели из словаря.

    Возвращает три объекта: словарь обученных лучших моделей (те же ключи, что у models),
    таблицу всех проверенных комбинаций и словарь лучших параметров.
    """
    param_grids = PARAM_GRIDS if param_grids is None else param_grids
    tuned, tables, best_params = {}, [], {}
    for name, model in models.items():
        search = tune_model(model, param_grids[name], X_train, y_train)
        tuned[name] = search.best_estimator_
        best_params[name] = {
            key.removeprefix("model__"): value for key, value in search.best_params_.items()
        }
        tables.append(_search_table(name, search))
    return tuned, pd.concat(tables, ignore_index=True), best_params


def best_cv_scores(tuning_table):
    """CV-метрики выбранных комбинаций: строки — модели, столбцы — CV_TABLE_COLUMNS."""
    chosen = tuning_table[tuning_table["Выбрана"]]
    return chosen.set_index("Модель")[CV_TABLE_COLUMNS]


def count_close_to_best(tuning_table):
    """Для каждой модели: сколько комбинаций отстают от выбранной по CV ROC-AUC
    не больше, чем на её std по фолдам (такие комбинации по кросс-валидации неотличимы)."""
    counts = {}
    for name, group in tuning_table.groupby("Модель", sort=False):
        best = group[group["Выбрана"]].iloc[0]
        close = group["CV ROC-AUC"] >= best["CV ROC-AUC"] - best["CV ROC-AUC (std)"]
        counts[name] = int(close.sum())
    return pd.Series(counts, name="Комбинаций в пределах std")


def to_markdown_table(table, digits=4):
    """Таблица pandas в markdown (для README); NaN выводится как «—»."""

    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "—" if np.isnan(value) else f"{value:.{digits}f}"
        return str(value)

    columns = list(table.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(columns) - 1)) + " |",
    ]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)
