import json
from pathlib import Path

from tensorflow import keras
from tensorflow.keras import layers


# Настройки
project_dir = Path(__file__).absolute().parent
data_dir = project_dir / "dataset"
image_size = (150, 150)
batch_size = 16
epochs = 10
keras.utils.set_random_seed(42)

# Загружаем готовые папки. Keras берёт названия классов из train.
train_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "train"),
    image_size=image_size,
    batch_size=batch_size,
    seed=42,
)
class_names = train_ds.class_names
if len(class_names) < 2:
    raise SystemExit("В dataset/train нужны как минимум две папки классов.")

# В val используем тот же порядок классов, что и в train.
val_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "val"),
    class_names=class_names,
    image_size=image_size,
    batch_size=batch_size,
    seed=42,
    shuffle=False,
)

# Готовая свёрточная основа. На маленьком датасете она работает намного
# устойчивее, чем CNN с нуля; обучается только верхний слой.
base = keras.applications.MobileNetV2(
    include_top=False,
    weights="imagenet",
    input_shape=(*image_size, 3),
)
base.trainable = False

model = keras.Sequential([
    keras.Input(shape=(*image_size, 3)),
    layers.Rescaling(1 / 127.5, offset=-1),
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(len(class_names), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
model.fit(train_ds, validation_data=val_ds, epochs=epochs)

# Сохраняем модель и порядок классов для веб-сервиса.
model.save(project_dir / "model.keras")
(project_dir / "classes.json").write_text(
    json.dumps(class_names, ensure_ascii=False), encoding="utf-8")
print("Модель сохранена в model.keras, классы — в classes.json.")

# После обучения загружаем test с тем же размером фото и порядком классов.
test_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "test"),
    class_names=class_names,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False,
)
# evaluate() считает метрики на test без обновления весов.
metrics = model.evaluate(test_ds, return_dict=True, verbose=0)
print(f"Тестовая accuracy: {metrics['accuracy']:.1%}")
