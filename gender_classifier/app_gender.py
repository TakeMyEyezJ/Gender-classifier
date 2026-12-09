import json
import logging
from pathlib import Path

import tensorflow as tf
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from tensorflow import keras


class _NoHealthCheck(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "/health" not in record.getMessage()


ROOT = Path(__file__).absolute().parent
MODEL_PATH = ROOT / "model.keras"
CLASSES_PATH = ROOT / "classes.json"
LABELS = {"men": "Мужчина", "women": "Женщина"}

if not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
    raise SystemExit("Сначала обучите модель через train_gender.py.")

model = keras.models.load_model(MODEL_PATH, compile=False)
class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
# Вход CNN имеет форму (число фото, высота, ширина, число каналов).
# Для изменения размера нужны только высота и ширина.
_, height, width, _ = model.input_shape
app = FastAPI(title="Классификация изображений: мужчина или женщина")


@app.get("/")
def home():
    return FileResponse(ROOT / "templates" / "index.html", media_type="text/html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(request: Request):
    # Масштабируем до размера, на котором обучалась CNN. Яркости нормализует Rescaling.
    image = tf.image.resize(image, (height, width), method="bilinear", antialias=True)
    # Добавляем ось батча, чтобы подать в CNN пакет из одного фото.
    batch = tf.expand_dims(image, axis=0)
    predictions = model.predict(batch, verbose=0)
    # Каждая строка содержит оценки классов для одного фото. В батче одно фото.
    scores = predictions[0]
    # Индекс максимальной оценки совпадает с номером класса.
    predicted_class = int(scores.argmax())
    class_name = class_names[predicted_class]
    return {
        "class": class_name,
        "label": LABELS.get(class_name, class_name)}


if __name__ == "__main__":
    logging.getLogger("uvicorn.access").addFilter(_NoHealthCheck())
    uvicorn.run(app, host="127.0.0.1", port=8000)
