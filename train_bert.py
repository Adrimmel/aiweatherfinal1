
import torch
import pandas as pd
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

MODEL_NAME  = "DeepPavlov/rubert-base-cased"
OUTPUT_DIR  = "./intent_model"
RESULTS_DIR = "./results"

# ---------------------------------------------------------------------------
# 1. Загрузка датасета
# ---------------------------------------------------------------------------

print("Загрузка датасета...")
df = pd.read_csv("dataset.csv")

print(f"Всего примеров: {len(df)}")
print("Распределение по интентам:")
print(df["intent"].value_counts())
print()

label2id = {label: idx for idx, label in enumerate(df["intent"].unique())}
id2label = {v: k for k, v in label2id.items()}

print("Маппинг интентов:")
for label, idx in sorted(label2id.items(), key=lambda x: x[1]):
    print(f"  {idx} → {label}")
print()

df["label"] = df["intent"].map(label2id)
NUM_LABELS = len(label2id)

# ---------------------------------------------------------------------------
# 2. Train / val split
# ---------------------------------------------------------------------------

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df["label"].tolist(),
)

print(f"Обучающая: {len(train_texts)}  |  Валидационная: {len(val_texts)}\n")

# ---------------------------------------------------------------------------
# 3. Токенизатор
# ---------------------------------------------------------------------------

print(f"Загрузка токенизатора: {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(texts):
    return tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")

train_encodings = tokenize(train_texts)
val_encodings   = tokenize(val_texts)

# ---------------------------------------------------------------------------
# 4. Dataset
# ---------------------------------------------------------------------------

class IntentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels    = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = IntentDataset(train_encodings, train_labels)
val_dataset   = IntentDataset(val_encodings,   val_labels)

# ---------------------------------------------------------------------------
# 5. Модель
# ---------------------------------------------------------------------------

print(f"Загрузка модели: {MODEL_NAME}...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=id2label,
    label2id=label2id,
)

# ---------------------------------------------------------------------------
# 6. Метрика
# ---------------------------------------------------------------------------

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, predictions)}

# ---------------------------------------------------------------------------
# 7. Обучение
# ---------------------------------------------------------------------------

training_args = TrainingArguments(
    output_dir=RESULTS_DIR,
    num_train_epochs=15,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    save_strategy="epoch",
    warmup_ratio=0.1,
    weight_decay=0.01,
    logging_steps=10,
    learning_rate=3e-5,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

print("\nНачинаем Fine-Tuning RuBERT...")
trainer.train()

# ---------------------------------------------------------------------------
# 8. Оценка
# ---------------------------------------------------------------------------

print("\nОценка на валидационной выборке...")
predictions_output = trainer.predict(val_dataset)
y_pred = np.argmax(predictions_output.predictions, axis=1)
y_true = val_labels

print(f"Точность: {accuracy_score(y_true, y_pred):.2%}\n")
print(classification_report(y_true, y_pred,
    target_names=[id2label[i] for i in range(NUM_LABELS)], zero_division=0))

# ---------------------------------------------------------------------------
# 9. Сохранение
# ---------------------------------------------------------------------------

print(f"Сохранение модели в '{OUTPUT_DIR}'...")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"✅ Готово! Модель сохранена в: {OUTPUT_DIR}/")

# ---------------------------------------------------------------------------
# 10. Быстрый тест
# ---------------------------------------------------------------------------

def predict_intent(text: str) -> tuple:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)[0]
    predicted = torch.argmax(outputs.logits, dim=1).item()
    return id2label[predicted], probs[predicted].item()

print("\n--- Тест предсказаний ---")
test_phrases = [
    "будет ли дождь завтра в Москве",
    "погода вчера в Питере",
    "прогноз на ближайшие дни",
    "привет, как дела",
    "покажи статистику",
    "расскажи анекдот",
    "пошути",
    "пока",
    "что ты умеешь",
    "история моих запросов",
    "в Казани холодно?",
    "покажи топ городов",
]

for phrase in test_phrases:
    intent, conf = predict_intent(phrase)
    status = "✅" if conf >= 0.7 else "⚠️"
    print(f"{status} '{phrase}' → {intent} ({conf:.0%})")
