"""
Практика №6.
Борьба с переобучением и улучшение регрессионной модели.
California Housing.
"""

import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score


# -------------------------------------------------
# Настройки
# -------------------------------------------------

FEATURES = ["MedInc", "HouseAge", "AveRooms"]

TARGET = "MedHouseVal"

NOISE_FEATURES = 100


# -------------------------------------------------
# 1. Загрузка и подготовка данных
# -------------------------------------------------

housing = fetch_california_housing(as_frame=True)

df = housing.frame.copy()

df = df.dropna()

print("=" * 60)
print("ПРАКТИЧЕСКАЯ РАБОТА №6")
print("БОРЬБА С ПЕРЕОБУЧЕНИЕМ")
print("=" * 60)

print("\nРазмер датасета:", df.shape)

# -------------------------------------------------
# 2. Разделение на X и Y
# -------------------------------------------------

X = df[FEATURES].copy()

y = df[TARGET]

print("\nПризнаки:", FEATURES)

print("Целевая переменная:", TARGET)

# -------------------------------------------------
# 3. Разделение на обучающую и тестовую выборки
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# Искусственно ограничиваем обучающую выборку,
# чтобы продемонстрировать переобучение
TRAIN_LIMIT = 300

train_indices = X_train.sample(
    n=TRAIN_LIMIT,
    random_state=42
).index

X_train = X_train.loc[train_indices].copy()
y_train = y_train.loc[train_indices].copy()

print("\nОграничение обучающей выборки:")
print("Обучающих объектов:", len(X_train))
print("Тестовых объектов:", len(X_test))

print("\nРазмер обучающей выборки:", X_train.shape)
print("Размер тестовой выборки:", X_test.shape)

# -------------------------------------------------
# 4. Масштабирование исходных данных
# -------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------
# 5. Обучение базовой линейной регрессии
# -------------------------------------------------

baseline_model = LinearRegression()

baseline_model.fit(
    X_train_scaled,
    y_train
)

baseline_train_r2 = r2_score(
    y_train,
    baseline_model.predict(X_train_scaled)
)

baseline_test_r2 = r2_score(
    y_test,
    baseline_model.predict(X_test_scaled)
)

print("\nБАЗОВАЯ МОДЕЛЬ")

print(f"R2 на обучении: {baseline_train_r2:.4f}")

print(f"R2 на тесте: {baseline_test_r2:.4f}")

# -------------------------------------------------
# 6. Добавление 100 случайных шумовых признаков
# -------------------------------------------------

rng = np.random.default_rng(42)

noise_train = rng.normal(
    0,
    1,
    (X_train_scaled.shape[0], NOISE_FEATURES)
)

noise_test = rng.normal(
    0,
    1,
    (X_test_scaled.shape[0], NOISE_FEATURES)
)

# Добавляем шум к масштабированным данным.

X_train_noisy = np.hstack([
    X_train_scaled,
    noise_train
])

X_test_noisy = np.hstack([
    X_test_scaled,
    noise_test
])

print("\nКоличество исходных признаков:", X_train_scaled.shape[1])

print("Количество шумовых признаков:", NOISE_FEATURES)

print("Общее количество признаков:", X_train_noisy.shape[1])

# -------------------------------------------------
# 7. Повторное масштабирование зашумленных данных
# -------------------------------------------------

noisy_scaler = StandardScaler()

X_train_noisy_scaled = noisy_scaler.fit_transform(
    X_train_noisy
)

X_test_noisy_scaled = noisy_scaler.transform(
    X_test_noisy
)

# -------------------------------------------------
# 8. Обучение LinearRegression на зашумленных данных
# -------------------------------------------------

noisy_model = LinearRegression()

noisy_model.fit(
    X_train_noisy_scaled,
    y_train
)

noisy_train_r2 = r2_score(
    y_train,
    noisy_model.predict(X_train_noisy_scaled)
)

noisy_test_r2 = r2_score(
    y_test,
    noisy_model.predict(X_test_noisy_scaled)
)

print("\nЛИНЕЙНАЯ РЕГРЕССИЯ С ШУМОВЫМИ ПРИЗНАКАМИ")

print(f"R2 на обучении: {noisy_train_r2:.4f}")

print(f"R2 на тесте: {noisy_test_r2:.4f}")

# -------------------------------------------------
# 9. Подбор alpha для Ridge-регрессии
# -------------------------------------------------

alphas = [0.1, 1, 10, 100, 1000, 5000, 10000, 20000, 50000]

ridge_results = []

print("\nРЕЗУЛЬТАТЫ RIDGE")

for alpha in alphas:

    ridge_model = Ridge(alpha=alpha)

    ridge_model.fit(
        X_train_noisy_scaled,
        y_train
    )

    predictions = ridge_model.predict(
        X_test_noisy_scaled
    )

    test_r2 = r2_score(
        y_test,
        predictions
    )

    ridge_results.append((alpha, test_r2))

    print(
        f"Ridge alpha={alpha}: "
        f"R2 на тесте = {test_r2:.4f}"
    )

# -------------------------------------------------
# 10. Выбор лучшей Ridge-модели
# -------------------------------------------------

best_alpha, best_r2 = max(
    ridge_results,
    key=lambda x: x[1]
)

# -------------------------------------------------
# 11. Расчет изменения качества
# -------------------------------------------------

quality_drop = baseline_test_r2 - noisy_test_r2

ridge_improvement = best_r2 - noisy_test_r2

ridge_difference = baseline_test_r2 - best_r2

print("\nЛУЧШАЯ МОДЕЛЬ RIDGE")

print(f"Лучшее alpha: {best_alpha}")

print(f"Лучший R2: {best_r2:.4f}")

# -------------------------------------------------
# 12. Итоговая таблица
# -------------------------------------------------

if noisy_test_r2 < baseline_test_r2:
    noisy_conclusion = "Качество ухудшилось"
else:
    noisy_conclusion = "Качество не ухудшилось"

if best_r2 >= baseline_test_r2:
    ridge_conclusion = "Базовое качество восстановлено"
elif best_r2 > noisy_test_r2:
    ridge_conclusion = "Качество частично восстановлено"
else:
    ridge_conclusion = "Улучшения качества нет"

results = pd.DataFrame({

    "Модель / условия": [
        "Базовая LinearRegression",
        "LinearRegression + шум",
        f"Ridge + шум (alpha={best_alpha})"
    ],

    "R2 на test": [
        baseline_test_r2,
        noisy_test_r2,
        best_r2
    ],

    "Вывод": [
        "Наш ориентир",
        noisy_conclusion,
        ridge_conclusion
    ]
})

print("\nИТОГОВАЯ ТАБЛИЦА")

print(
    results.to_string(
        index=False,
        formatters={"R2 на test": lambda x: f"{x:.6f}"}
    )
)

# -------------------------------------------------
# 13. Ответы на контрольные вопросы
# -------------------------------------------------

print("\nОТВЕТЫ НА КОНТРОЛЬНЫЕ ВОПРОСЫ")

print(
    f"\n1. Падение качества после добавления шума: "
    f"{quality_drop:.6f}"
)

print(
    f"\n2. Лучшее значение alpha для Ridge: {best_alpha}"
)

print(f"Лучший R2 Ridge: {best_r2:.6f}")

print("\n3. Удалось ли вернуть качество к базовому уровню?")

if best_r2 >= baseline_test_r2:

    print("Да, базовое качество восстановлено.")

else:

    print("Нет, полностью восстановить качество не удалось.")

    print(
        f"Улучшение относительно LinearRegression с шумом: "
        f"{ridge_improvement:.6f}"
    )

    print(
        f"Разница с базовым результатом: "
        f"{ridge_difference:.6f}"
    )

print("\nПрактическая работа №6 завершена.")