"""ИС-МО, практика № 4: SMOTE, кривые обучения и GridSearchCV.

Использует функции из практики 3 (lab3/task3.py).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline  # применяет SMOTE только при fit
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     learning_curve)
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent.parent / "lab3"))
from task3 import SEED, evaluate, forest, load_data, split, train_models

# Создаем папку для графиков (в директории 4-й лабы)
HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)

DROP_CLASSES = [3, 8]  # редкие классы

# Модели с прошлой лабы
scores3 = train_models()
plt.close("all")  

print("\n" + "=" * 20, "ПРАКТИКА 4", "=" * 20)

df = load_data()
df4 = df[~df["quality"].isin(DROP_CLASSES)]
print(f"Убраны классы {DROP_CLASSES}: осталось {len(df4)} из {len(df)} объектов")
X_train, X_test, y_train, y_test = split(df4)

# ИСПРАВЛЕНИЕ 1: Извлекаем именно Macro-F1 из словаря и находим максимум
best_p3_score = max(v["Macro-F1"] for v in scores3.values())
results = {"Базовая модель (практика 3, 6 классов)": best_p3_score}

base = forest(class_weight="balanced").fit(X_train, y_train)
results["+ class_weight, без редких классов"] = evaluate(
    "Практика 4: class_weight", base, X_test, y_test)["Macro-F1"]

# 1. SMOTE (только на train)
X_res, y_res = SMOTE(random_state=SEED).fit_resample(X_train, y_train)
print("\nTrain после SMOTE:")
print(y_res.value_counts().sort_index())

smote_rf = forest(class_weight="balanced").fit(X_res, y_res)
results["+ SMOTE"] = evaluate("Практика 4: SMOTE", smote_rf, X_test, y_test)["Macro-F1"]

# 2. Подготовка к GridSearchCV
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=SEED)),
    ("model", forest(class_weight="balanced")),
])

# 3. GridSearchCV (боремся с переобучением). 36 вариантов датасета тут. После выбора победителя еще раз обучаем его заного на вссем тесте
grid = GridSearchCV(
    pipe,
    {
        "model__max_depth": [3, 5, 7], # Убрали None, чтобы деревья не были бесконечно глубокими
        "model__n_estimators": [50, 100],
        "model__min_samples_leaf": [5, 10, 20], # Запрещаем листья с 1-2 объектами
        "model__min_samples_split": [10, 20]    # Запрещаем делить узлы с малым числом объектов
    },
    cv=cv, scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train)

print(f"\nЛучшие параметры: {grid.best_params_}")
print(f"Макро-F1 на кросс-валидации: {grid.best_score_:.3f}")

# Оцениваем лучшую модель на тесте
results["+ GridSearchCV (с SMOTE)"] = evaluate(
    "Практика 4: GridSearchCV", grid.best_estimator_, X_test, y_test)["Macro-F1"]

# 4. Кривые обучения
sizes, train_scores, val_scores = learning_curve(
    grid.best_estimator_, X_train, y_train, cv=cv, scoring="f1_macro",
    train_sizes=np.linspace(0.5, 1.0, 6), shuffle=True, # Обучаем на 50, 60, 70 и т.д процентах. (300, 360, 420 на графике)
    random_state=SEED, n_jobs=-1)

print("\nКривые обучения (макро-F1) для лучшей модели:")
for n, tr, va in zip(sizes, train_scores.mean(axis=1), val_scores.mean(axis=1)):
    print(f"  n={n:4d}  train={tr:.3f}  validation={va:.3f}")

# Строим и сохраняем график
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(sizes, train_scores.mean(axis=1), "o-", label="train")
ax.plot(sizes, val_scores.mean(axis=1), "o-", label="validation")
ax.set_xlabel("Размер обучающей выборки")
ax.set_ylabel("Макро-F1")
ax.set_title("Кривые обучения (после GridSearchCV)")
ax.legend()
ax.grid()

plt.savefig(FIG_DIR / "learning_curve_gridsearch.png", bbox_inches="tight")
plt.close(fig)

# 5. Итоговая таблица
print("\nИтоговая таблица")
print(pd.Series(results, name="Макро-F1 (test)").round(3).to_string())
print(f"\nГрафик кривых обучения сохранен в: {FIG_DIR / 'learning_curve_gridsearch.png'}")
