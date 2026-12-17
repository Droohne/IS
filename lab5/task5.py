"""
Практика №5. Регрессия: оценка стоимости домов California Housing.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


HERE = Path(__file__).resolve().parent
DATASETS = HERE.parent / "datasets"
DATA = DATASETS / "california_housing.csv"

TARGET = "MedHouseVal"

# Все признаки для исследования датасета
# (корреляция, статистика и общая информация).
# Эта переменная НЕ заменяется тремя выбранными признаками.
features = None

# Три признака для обучения моделей по заданию.
model_features = ["MedInc", "HouseAge", "AveRooms"]


def load_california():
    """Загрузка полного California Housing."""

    DATASETS.mkdir(parents=True, exist_ok=True)

    # Используем локальный CSV, если в нём есть целевая переменная.
    if DATA.exists():
        df = pd.read_csv(DATA)
        df.columns = df.columns.str.strip()

        if TARGET in df.columns:
            return df

        if "median_house_value" in df.columns:
            df = df.rename(
                columns={"median_house_value": TARGET}
            )
            return df

    # Если CSV содержит только признаки, загружаем полный датасет.
    print("Загрузка полного California Housing...")

    housing = fetch_california_housing(as_frame=True)

    df = housing.frame.copy()
    df.columns = df.columns.str.strip()

    df.to_csv(DATA, index=False)

    print("Полный датасет сохранён:", DATA)

    return df


def save_and_show(name):
    """Сохранение и отображение графика."""

    plt.tight_layout()
    plt.savefig(HERE / name, dpi=120)
    plt.show()


def main():

    print("=" * 60)
    print("ПРАКТИЧЕСКАЯ РАБОТА №5")
    print("РЕГРЕССИЯ: CALIFORNIA HOUSING")
    print("=" * 60)

    df = load_california()

    # -------------------------------------------------
    # 1. Исследование данных
    # -------------------------------------------------

    # Все 8 признаков для анализа.
    features = [c for c in df.columns if c != TARGET]

    print("\nДатасет California Housing")
    print("Размер:", df.shape)
    print("Все признаки для анализа:", features)
    print("Целевая переменная:", TARGET)

    # Проверяем пропуски.

    print("\nПропуски:\n", df.isna().sum())

    df = df.dropna().copy()

    print("\nПосле удаления пропусков:", df.shape)

    # Проверяем наличие выбранных признаков.

    for feature in model_features:
        if feature not in df.columns:
            raise ValueError(
                f"В датасете отсутствует признак: {feature}"
            )

    print("\nПризнаки для обучения моделей:", model_features)

    # Статистика целевой переменной.

    print("\nСтатистика стоимости домов:")
    print(df[TARGET].describe().round(3))

    # Корреляция всех признаков с ценой.

    print("\nКорреляция всех признаков с ценой:")
    print(df.corr(numeric_only=True)[TARGET].round(3))

    # -------------------------------------------------
    # 2. Гистограмма стоимости домов
    # -------------------------------------------------

    plt.figure(figsize=(7, 4))

    plt.hist(
        df[TARGET],
        bins=30,
        edgecolor="black"
    )

    plt.title("California Housing: распределение стоимости")
    plt.xlabel("Стоимость (сотни тысяч долларов)")
    plt.ylabel("Количество районов")

    save_and_show("california_hist.png")

    # -------------------------------------------------
    # 3. Графики зависимости выбранных признаков от цены
    # -------------------------------------------------

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5),
        sharey=True
    )

    for ax, feature in zip(axes, model_features):

        ax.scatter(
            df[feature],
            df[TARGET],
            alpha=0.3
        )

        ax.set_xlabel(feature)
        ax.set_ylabel("MedHouseVal")
        ax.set_title(f"{feature} и цена")

    save_and_show("california_features.png")

    # -------------------------------------------------
    # 4. Разделение данных
    # -------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        df[model_features],
        df[TARGET],
        test_size=0.2,
        random_state=42
    )

    # -------------------------------------------------
    # 5. Обучение моделей
    # -------------------------------------------------

    models = {

        "LinearRegression": LinearRegression(),

        "DecisionTree": DecisionTreeRegressor(
            max_depth=3,
            random_state=42
        ),

        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=100,
            random_state=42
        )
    }

    rows = []
    predictions = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        predictions[name] = y_pred

        rows.append({
            "Модель": name,
            "MAE": mean_absolute_error(y_test, y_pred),
            "MSE": mean_squared_error(y_test, y_pred),
            "R2": r2_score(y_test, y_pred)
        })

    # -------------------------------------------------
    # 6. Интерпретация линейной модели
    # -------------------------------------------------

    linear = models["LinearRegression"]

    print("\nИнтерпретация линейной модели")

    print(
        "intercept_:",
        round(linear.intercept_, 3)
    )

    print(
        "Свободный член в долларах:",
        round(linear.intercept_ * 100000, 2)
    )

    print("\nКоэффициенты модели:")

    descriptions = {
        "MedInc": "увеличении медианного дохода на 10 000 $",
        "HouseAge": "увеличении возраста домов на 1 год",
        "AveRooms": "увеличении среднего количества комнат на 1"
    }

    for feature, coef in zip(model_features, linear.coef_):

        effect = coef * 100000

        direction = (
            "увеличивается"
            if effect > 0
            else "уменьшается"
        )

        print(
            f"{feature}: {coef:.4f} -> при "
            f"{descriptions[feature]} "
            f"прогнозируемая стоимость "
            f"{direction} примерно на "
            f"{abs(effect):.0f} $ (при прочих равных)"
        )

    # -------------------------------------------------
    # 7. Сравнение моделей
    # -------------------------------------------------

    results = pd.DataFrame(rows).set_index("Модель")

    print("\nСравнение моделей:")
    print(results.round(4))

    best = results["R2"].idxmax()

    print("\nЛучшая модель по R2:", best)

    # -------------------------------------------------
    # 8. Реальные и предсказанные значения
    # -------------------------------------------------

    y_best = predictions[best]

    limits = [
        min(y_test.min(), y_best.min()),
        max(y_test.max(), y_best.max())
    ]

    plt.figure(figsize=(6, 6))

    plt.scatter(
        y_test,
        y_best,
        alpha=0.4
    )

    plt.plot(
        limits,
        limits,
        "r--",
        label="Идеальное предсказание"
    )

    plt.title(f"California Housing: {best}")
    plt.xlabel("Реальная стоимость")
    plt.ylabel("Предсказанная стоимость")
    plt.legend()

    save_and_show("california_real_vs_pred.png")

    # -------------------------------------------------
    # 9. Сохранение результатов
    # -------------------------------------------------

    results.to_csv(HERE / "results.csv")

    print("\nРезультаты сохранены в lab5/results.csv")

    print("\nИспользованные для обучения признаки:")
    print(model_features)

    print("\nПрактическая работа №5 завершена.")


if __name__ == "__main__":
    main()