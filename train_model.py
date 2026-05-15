
import numpy as np
import pandas as pd
import joblib
import spacy
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score

# ---------------------------------------------------------------------------
# 1. Загрузка spaCy
# ---------------------------------------------------------------------------

print("Загрузка языковой модели spaCy (с Word Embeddings)...")
try:
    nlp = spacy.load("ru_core_news_md")
    print("✅ Загружена ru_core_news_md (полные Word Embeddings)")
except OSError:
    print("⚠️  ru_core_news_md не найдена, используем ru_core_news_sm")
    print("   Для лучшего качества: python -m spacy download ru_core_news_md")
    nlp = spacy.load("ru_core_news_sm")

test_doc = nlp("тест")
print(f"Размерность вектора: {test_doc.vector.shape[0]}\n")

# ---------------------------------------------------------------------------
# 2. Векторизация
# ---------------------------------------------------------------------------

def vectorize(text: str) -> np.ndarray:
    return nlp(text.lower()).vector

# ---------------------------------------------------------------------------
# 3. Загрузка датасета
# ---------------------------------------------------------------------------

print("Загрузка датасета...")
data = pd.read_csv("dataset.csv")

print(f"Всего примеров: {len(data)}")
print("Распределение по интентам:")
print(data["intent"].value_counts())
print()

texts  = data["text"].tolist()
labels = data["intent"].tolist()

# ---------------------------------------------------------------------------
# 4. Векторизация
# ---------------------------------------------------------------------------

print("Векторизация текстов...")
X = np.array([vectorize(text) for text in texts])
print(f"Матрица признаков: {X.shape}\n")

# ---------------------------------------------------------------------------
# 5. Разделение на train / test
# ---------------------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f"Обучающая выборка: {len(X_train)} примеров")
print(f"Тестовая выборка:  {len(X_test)} примеров\n")

# ---------------------------------------------------------------------------
# 6. Обучение
# ---------------------------------------------------------------------------

print("Обучение LogisticRegression на Word Embeddings...")
model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
model.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# 7. Кросс-валидация
# ---------------------------------------------------------------------------

cv_scores = cross_val_score(model, X, labels, cv=5, scoring="accuracy")
print(f"\nКросс-валидация (5-fold): {cv_scores.mean():.2%} ± {cv_scores.std():.2%}")

# ---------------------------------------------------------------------------
# 8. Оценка
# ---------------------------------------------------------------------------

y_pred   = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Точность на тесте: {accuracy:.2%}\n")
print("Подробный отчёт:")
print(classification_report(y_test, y_pred, zero_division=0))

# ---------------------------------------------------------------------------
# 9. Сохранение
# ---------------------------------------------------------------------------

print("Сохранение модели...")
joblib.dump(model, "model.pkl")
print("✅ Готово! Сохранён model.pkl\n")

# ---------------------------------------------------------------------------
# 10. Тест предсказаний
# ---------------------------------------------------------------------------

def predict(text: str):
    vector = vectorize(text).reshape(1, -1)
    proba  = model.predict_proba(vector)
    conf   = float(max(proba[0]))
    intent = model.predict(vector)[0]
    return intent, conf

print("--- Тест предсказаний ---")
test_phrases = [
    "будет ли дождь завтра в Москве",
    "погода вчера в Питере",
    "прогноз на следующую неделю",
    "прогноз на выходные",
    "привет, как дела",
    "покажи статистику",
    "пока",
    "расскажи анекдот",
    "пошути",
    "что ты умеешь",
    "история моих запросов",
    "в Казани холодно?",
    "покажи топ городов",
]

for phrase in test_phrases:
    intent, conf = predict(phrase)
    status = "✅" if conf >= 0.5 else "⚠️"
    print(f"{status} '{phrase}' → {intent} ({conf:.0%})")
