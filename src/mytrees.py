"""Собственная реализация решающего дерева CART (классификация и регрессия) только на numpy.

Используется в лабораторных 3 (решающее дерево), 4 (случайный лес) и 5 (градиентный бустинг).
Разбиения ищутся точно: для каждого признака значения сортируются, а кумулятивные суммы по отсортированным
объектам дают качество всех возможных порогов сразу.
"""
import numpy as np


class _BaseTree:
    """Общая логика построения дерева: пошаговый рост, остановка, предсказание по листьям."""

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, random_state=0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features      # None — все признаки, "sqrt", целое число или доля (для случайного леса)
        self.random_state = random_state

    # ----- вспомогательные методы -----
    def _n_features_to_try(self, d):
        mf = self.max_features
        if mf is None:
            return d
        if mf == "sqrt":
            return max(1, int(np.sqrt(d)))
        if isinstance(mf, float):
            return max(1, int(mf * d))
        return max(1, min(int(mf), d))

    def _chunks(self, m, f, width):
        """Разбиваем признаки на блоки, чтобы не раздувать память (m x блок x width элементов)."""
        step = max(1, int(4_000_000 // max(1, m * width)))
        return [np.arange(i, min(i + step, f)) for i in range(0, f, step)]

    # ----- построение дерева -----
    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        self._rng = np.random.default_rng(self.random_state)
        sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self._prepare(np.asarray(y), sw)
        self.n_features_in_ = d
        feature, threshold, left, right, value = [], [], [], [], []

        def new_node(idx):
            feature.append(-1); threshold.append(0.0); left.append(-1); right.append(-1)
            value.append(self._leaf_value(idx))
            return len(feature) - 1

        stack = [(new_node(np.arange(n)), np.arange(n), 0)]
        while stack:
            node, idx, depth = stack.pop()
            if (self.max_depth is not None and depth >= self.max_depth) or len(idx) < self.min_samples_split \
                    or len(idx) < 2 * self.min_samples_leaf or self._is_pure(idx):
                continue                                 # узел становится листом
            split = self._best_split(X[idx], idx)
            if split is None:
                continue                                 # нет допустимого разбиения
            f, thr = split
            go_left = X[idx, f] <= thr
            li, ri = idx[go_left], idx[~go_left]
            feature[node], threshold[node] = f, thr
            left[node], right[node] = new_node(li), new_node(ri)
            stack.append((left[node], li, depth + 1))
            stack.append((right[node], ri, depth + 1))

        self.feature_, self.threshold_ = np.array(feature), np.array(threshold)
        self.left_, self.right_, self.value_ = np.array(left), np.array(right), np.array(value)
        return self

    def _best_split(self, Xn, idx):
        m, d = Xn.shape
        k = self._n_features_to_try(d)
        feats = np.arange(d) if k >= d else self._rng.choice(d, size=k, replace=False)
        best = (-np.inf, None, None)
        pos = np.arange(1, m)[:, None]                    # число объектов слева для каждого порога
        for block in self._chunks(m, len(feats), self._width()):
            cols = feats[block]
            Xf = Xn[:, cols]
            order = np.argsort(Xf, axis=0, kind="stable")
            Xs = np.take_along_axis(Xf, order, axis=0)
            score = self._split_scores(idx, order)        # (m-1, блок): чем больше, тем лучше разбиение
            valid = (Xs[1:] > Xs[:-1]) & (pos >= self.min_samples_leaf) & (m - pos >= self.min_samples_leaf)
            score = np.where(valid, score, -np.inf)
            j = int(np.argmax(score))
            r, c = divmod(j, score.shape[1])
            if score[r, c] > best[0]:
                lo, hi = Xs[r, c], Xs[r + 1, c]
                thr = (lo + hi) / 2.0
                best = (score[r, c], cols[c], thr if thr < hi else lo)   # порог между двумя соседними значениями
        return None if best[1] is None else (int(best[1]), float(best[2]))

    # ----- предсказание -----
    def _apply(self, X):
        X = np.asarray(X, dtype=float)
        node = np.zeros(len(X), dtype=int)
        while True:
            f = self.feature_[node]
            active = f >= 0
            if not active.any():
                return node
            a = np.where(active)[0]
            go_left = X[a, f[a]] <= self.threshold_[node[a]]
            node[a] = np.where(go_left, self.left_[node[a]], self.right_[node[a]])

    def get_depth(self):
        depth = np.zeros(len(self.feature_), dtype=int)
        for i in range(len(self.feature_)):               # дети всегда имеют больший индекс, чем родитель
            if self.feature_[i] >= 0:
                depth[self.left_[i]] = depth[self.right_[i]] = depth[i] + 1
        return int(depth.max())

    def get_n_leaves(self):
        return int((self.feature_ < 0).sum())


class MyDecisionTreeClassifier(_BaseTree):
    """Дерево классификации: критерий gini или entropy, поддержка class_weight="balanced" и sample_weight."""

    def __init__(self, criterion="gini", class_weight=None, **kwargs):
        super().__init__(**kwargs)
        self.criterion = criterion
        self.class_weight = class_weight

    def _prepare(self, y, sw):
        self.classes_, yi = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        if self.class_weight == "balanced":
            sw = sw * (len(yi) / (K * np.bincount(yi)))[yi]
        self._W = np.eye(K)[yi] * sw[:, None]              # взвешенный one-hot (n, K)

    def _width(self):
        return len(self.classes_)

    def _leaf_value(self, idx):
        w = self._W[idx].sum(axis=0)
        return w / w.sum()

    def _is_pure(self, idx):
        return (self._W[idx].sum(axis=0) > 0).sum() <= 1

    def _split_scores(self, idx, order):
        W = self._W[idx]
        left = np.cumsum(W[order], axis=0)[:-1]            # (m-1, блок, K): накопленные веса классов слева
        right = W.sum(axis=0) - left
        nl, nr = left.sum(-1), right.sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.criterion == "gini":                   # минимизировать взвешенный gini = максимизировать эту сумму
                return (left ** 2).sum(-1) / nl + (right ** 2).sum(-1) / nr
            plogp = lambda a, n: np.where(a > 0, a * np.log(a / n[..., None]), 0.0).sum(-1)
            return plogp(left, nl) + plogp(right, nr)      # -взвешенная энтропия (максимизируем)

    def predict_proba(self, X):
        return self.value_[self._apply(X)]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class MyDecisionTreeRegressor(_BaseTree):
    """Дерево регрессии: критерий — сумма квадратов ошибок (MSE), значение листа — взвешенное среднее."""

    def _prepare(self, y, sw):
        self._y = y.astype(float)
        self._sw = sw

    def _width(self):
        return 1

    def _leaf_value(self, idx):
        return np.average(self._y[idx], weights=self._sw[idx])

    def _is_pure(self, idx):
        y = self._y[idx]
        return y.max() == y.min()

    def _split_scores(self, idx, order):
        w, wy = self._sw[idx], (self._sw * self._y)[idx]
        wl = np.cumsum(w[order], axis=0)[:-1]
        sl = np.cumsum(wy[order], axis=0)[:-1]
        wr, sr = w.sum() - wl, wy.sum() - sl
        with np.errstate(divide="ignore", invalid="ignore"):
            return sl ** 2 / wl + sr ** 2 / wr             # максимизация эквивалентна минимизации SSE после разбиения

    def predict(self, X):
        return self.value_[self._apply(X)]
