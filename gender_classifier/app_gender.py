import json
import logging
import os
from pathlib import Path

import tensorflow as tf
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from tensorflow import keras


ROOT = Path(__file__).absolute().parent
MODEL_PATH = ROOT / "model.keras"
CLASSES_PATH = ROOT / "classes.json"
LABELS = {"men": "Мужчина", "women": "Женщина"}

if not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
    raise SystemExit("Сначала обучите модель через train_gender.py.")

model = keras.models.load_model(MODEL_PATH, compile=False)
class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
_, height, width, _ = model.input_shape
app = FastAPI(title="Классификация изображений: мужчина или женщина")


@app.get("/")
def home():
    return FileResponse(ROOT / "templates" / "index.html", media_type="text/html")


@app.post("/predict")
async def predict(request: Request):
    photo = await request.body()
    try:
        image = tf.io.decode_image(photo, channels=3, expand_animations=False)
    except (tf.errors.OpError, ValueError, Exception) as error:
        raise HTTPException(400, "Выберите читаемый JPG или PNG.") from error

    image = tf.image.resize(image, (height, width), method="bilinear", antialias=True)
    batch = tf.expand_dims(image, axis=0)
    predictions = model.predict(batch, verbose=0)
    scores = predictions[0]
    predicted_class = int(scores.argmax())
    class_name = class_names[predicted_class]
    return {"class": class_name, "label": LABELS.get(class_name, class_name)}


if __name__ == "__main__":
    logging.getLogger("uvicorn.access")
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
