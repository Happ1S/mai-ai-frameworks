"""Собственная реализация случайного леса только на numpy: bagging поверх собственных деревьев CART.

Используется в лабораторной 4 (случайный лес). Каждое дерево обучается на бутстрэп-выборке,
а в каждом узле перебирается случайное подмножество признаков (max_features) — обе идеи
реализует базовое дерево из src/mytrees.py, лес лишь управляет ансамблем и усредняет предсказания.
"""
import numpy as np

from mytrees import MyDecisionTreeClassifier, MyDecisionTreeRegressor


class _BaseForest:
    """Общая логика ансамбля: обучение n_estimators деревьев на бутстрэп-подвыборках."""

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features="sqrt", bootstrap=True, random_state=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features      # как в sklearn: "sqrt", None (все), целое число или доля
        self.bootstrap = bootstrap
        self.random_state = random_state

    def _tree_params(self):
        return {"max_depth": self.max_depth, "min_samples_split": self.min_samples_split,
                "min_samples_leaf": self.min_samples_leaf, "max_features": self.max_features}

    def _make_tree(self, seed):
        raise NotImplementedError

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        n = len(X)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for i in range(self.n_estimators):
            # бутстрэп: выборка с возвращением того же размера; без возвращения — все объекты
            idx = rng.choice(n, size=n, replace=True) if self.bootstrap else np.arange(n)
            tree = self._make_tree(seed=int(rng.integers(2**31)))
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
        return self

    def get_n_leaves(self):
        return [t.get_n_leaves() for t in self.trees_]


class MyRandomForestClassifier(_BaseForest):
    """Случайный лес для классификации: усреднение вероятностей деревьев (soft voting)."""

    def __init__(self, class_weight=None, **kwargs):
        super().__init__(**kwargs)
        self.class_weight = class_weight

    def _make_tree(self, seed):
        return MyDecisionTreeClassifier(class_weight=self.class_weight, random_state=seed,
                                        **self._tree_params())

    def fit(self, X, y):
        super().fit(X, y)
        self.classes_ = self.trees_[0].classes_
        return self

    def predict_proba(self, X):
        proba = np.mean([t.predict_proba(X) for t in self.trees_], axis=0)
        return proba

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class MyRandomForestRegressor(_BaseForest):
    """Случайный лес для регрессии: среднее арифметическое предсказаний деревьев."""

    def __init__(self, max_features=None, **kwargs):
        # как в sklearn RandomForestRegressor: по умолчанию используются все признаки
        super().__init__(max_features=max_features, **kwargs)

    def _make_tree(self, seed):
        return MyDecisionTreeRegressor(random_state=seed, **self._tree_params())

    def predict(self, X):
        return np.mean([t.predict(X) for t in self.trees_], axis=0)
