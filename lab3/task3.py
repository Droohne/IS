from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "datasets" / "WineQT.csv"
if not DATA.exists():
    DATA = HERE / "WineQT.csv"

# Создаем папку для графиков, если её еще нет
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)


def split(data):
    X = data.drop(columns="quality")
    y = data["quality"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    macro = f1_score(y_test, pred, average="macro", zero_division=0)
    print(f"\n--- {name} ---")
    print(f"Accuracy: {acc:.3f}   Macro-F1: {macro:.3f}")
    print(classification_report(y_test, pred, digits=3, zero_division=0))
    
    # Строим и сохраняем матрицу ошибок
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax)
    ax.set_title(name)
    
    # Очищаем имя файла от лишних символов (пробелов, двоеточий)
    safe_filename = name.replace(" ", "_").replace(":", "") + ".png"
    plt.savefig(FIG_DIR / safe_filename, bbox_inches="tight")
    plt.close(fig) 
    
    return {"Accuracy": acc, "Macro-F1": macro}


def forest(**params):
    return RandomForestClassifier(random_state=SEED, **params)


def logreg():
    return Pipeline([("scaler", StandardScaler()),
                     ("model", LogisticRegression(max_iter=5000))])


def load_data():
    return pd.read_csv(DATA).drop(columns="Id")


def train_models():
    print("=" * 20, "ПРАКТИКА 3", "=" * 20)
    df = load_data()

    print(f"Объектов: {len(df)}, признаков: {df.shape[1] - 1}, "
          f"классов: {df['quality'].nunique()}")
    print(f"Пропусков: {df.isna().sum().sum()}")
    
    # Анализ признаков
    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    cat_cols = df.select_dtypes(exclude=['number']).columns.tolist()
    
    print(f"\nЧисловые признаки ({len(num_cols)}): {num_cols}")
    print(f"Категориальные признаки ({len(cat_cols)}): {cat_cols}")
    
    zeros_count = (df[num_cols] == 0).sum()
    cols_with_zeros = zeros_count[zeros_count > 0]
    if not cols_with_zeros.empty:
        print("\nПризнаки, содержащие нули:")
        print(cols_with_zeros.to_string())
    else:
        print("\nНулей в числовых признаках не обнаружено.")

    constant_cols = [col for col in df.columns if df[col].nunique() == 1]
    if constant_cols:
        print(f"\nПризнаки с одинаковыми показателями (константы): {constant_cols}")
    else:
        print("\nКонстантных признаков не обнаружено (все признаки уникальны).")
    # -------------------------------

    print("\nРаспределение классов:")
    print(df["quality"].value_counts().sort_index())

    # Строим и сохраняем график распределения классов
    fig, ax = plt.subplots(figsize=(8, 6))
    df["quality"].value_counts().sort_index().plot.bar(ax=ax)
    ax.set_title("Распределение классов")
    ax.set_xlabel("quality")
    ax.set_ylabel("Количество")
    plt.savefig(FIG_DIR / "class_distribution.png", bbox_inches="tight")
    plt.close(fig)

    X_train, X_test, y_train, y_test = split(df)

    models = {
        "LogisticRegression": logreg(),
        "RandomForest": forest(),
        "RandomForest balanced": forest(class_weight="balanced"),
    }
    scores3 = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        scores3[name] = evaluate(f"Практика 3: {name}", model, X_test, y_test)

    # Сравнение показателей моделей
    print("\n" + "=" * 20, "СРАВНЕНИЕ МОДЕЛЕЙ", "=" * 20)
    comparison_df = pd.DataFrame(scores3).T
    print(comparison_df.round(3).to_string())
    
    best_macro = comparison_df["Macro-F1"].idxmax()
    best_acc = comparison_df["Accuracy"].idxmax()
    
    print(f"\nЛучшая модель по общей точности (Accuracy): {best_acc}")
    print(f"Лучшая модель по балансу классов (Macro-F1): {best_macro}")
    print("Вывод: В условиях дисбаланса классов Macro-F1 является более показательной метрикой.")
    print(f"\nВсе графики сохранены в папку: {FIG_DIR}")
    # -------------------------------------------------

    return scores3


if __name__ == "__main__":
    train_models()
