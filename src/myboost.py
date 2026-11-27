"""Собственная реализация градиентного бустинга только на numpy, поверх собственных деревьев CART.

Используется в лабораторной 5 (градиентный бустинг).
- Регрессия: бустинг по квадратичной функции потерь — каждое дерево обучается на остатках y − F.
- Классификация: мультиклассовый бустинг по log-loss (deviance), как в sklearn: на каждой итерации
  строится по одному дереву на класс, обученному на остатках one-hot(y) − softmax(F).
Деревья — MyDecisionTreeRegressor из src/mytrees.py (лаба 3).
"""
import numpy as np

from mytrees import MyDecisionTreeRegressor


class _BaseBoosting:
    """Общая логика бустинга: n_estimators итераций с шагом learning_rate."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_split=2, min_samples_leaf=1, random_state=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def _make_tree(self, seed):
        return MyDecisionTreeRegressor(max_depth=self.max_depth,
                                       min_samples_split=self.min_samples_split,
                                       min_samples_leaf=self.min_samples_leaf,
                                       random_state=seed)

    def get_n_leaves(self):
        return [t.get_n_leaves() for row in self.trees_ for t in np.atleast_1d(row)]


class MyGradientBoostingRegressor(_BaseBoosting):
    """Градиентный бустинг для регрессии: loss="squared_error" (аналог MSE) и "absolute_error" (LAD).

    LAD-вариант повторяет sklearn: старт — медиана, дерево строится на псевдоостатках sign(y − F),
    а затем значение каждого листа заменяется медианой остатков y − F в этом листе (линейный поиск).
    """

    def __init__(self, loss="squared_error", **kwargs):
        super().__init__(**kwargs)
        self.loss = loss

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        # оптимальная константа: среднее для MSE, медиана для MAE
        self.init_ = float(y.mean()) if self.loss == "squared_error" else float(np.median(y))
        F = np.full(len(y), self.init_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            resid = y - F
            tree = self._make_tree(seed=int(rng.integers(2**31)))
            tree.fit(X, resid if self.loss == "squared_error" else np.sign(resid))
            if self.loss == "absolute_error":
                # линейный поиск: в каждом листе значение — медиана остатков (оптимум для MAE)
                node = tree._apply(X)
                for u in np.unique(node):
                    if tree.feature_[u] < 0:
                        tree.value_[u] = np.median(resid[node == u])
            F += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.init_)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
        return F


class MyGradientBoostingClassifier(_BaseBoosting):
    """Мультиклассовый градиентный бустинг по log-loss: K деревьев на итерацию (по одному на класс)."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, yi = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        Y = np.eye(K)[yi]                               # one-hot метки (n, K)
        rng = np.random.default_rng(self.random_state)
        F = np.zeros((len(X), K))                       # сырые ответы (логиты)
        self.trees_ = []                                # список итераций, в каждой K деревьев
        for _ in range(self.n_estimators):
            F -= F.max(axis=1, keepdims=True)           # численно устойчивый softmax
            P = np.exp(F); P /= P.sum(axis=1, keepdims=True)
            row = []
            for k in range(K):
                tree = self._make_tree(seed=int(rng.integers(2**31)))
                tree.fit(X, Y[:, k] - P[:, k])          # антиградиент log-loss по классу k
                F[:, k] += self.learning_rate * tree.predict(X)
                row.append(tree)
            self.trees_.append(row)
        return self

    def _raw(self, X):
        X = np.asarray(X, dtype=float)
        F = np.zeros((len(X), len(self.classes_)))
        for row in self.trees_:
            for k, tree in enumerate(row):
                F[:, k] += self.learning_rate * tree.predict(X)
        return F

    def predict_proba(self, X):
        F = self._raw(X)
        F -= F.max(axis=1, keepdims=True)
        P = np.exp(F); P /= P.sum(axis=1, keepdims=True)
        return P

    def predict(self, X):
        return self.classes_[self._raw(X).argmax(axis=1)]
