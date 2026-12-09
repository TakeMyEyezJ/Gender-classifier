# Классификация изображений: мужчина / женщина

## 1. Установите зависимости

Откройте проект в терминале с активным окружением и выполните команды из папки с `requirements.txt`.

```powershell
python --version
python -m pip install -r requirements.txt
python -c "import tensorflow as tf; print(tf.__version__)"
```

## 2. Датасет

Фото уже разложены по папкам:

```text
dataset/
  train/
    men/
    women/
  val/
    men/
    women/
  test/
    men/
    women/
```

В `train/val/test` лежат по 70/12/18 фото на класс (всего 200 фото).
`image_dataset_from_directory` берёт названия классов из имён папок внутри `train`.

## 3. Обучение

Запустите:

```powershell
python train_gender.py
```

Скрипт обучит модель на `train`, проверит на `val`, сохранит `model.keras` и `classes.json`,
а в конце выведет accuracy на `test`.

## 4. Веб-сервис

После обучения запустите:

```powershell
python app_gender.py
```

Откройте в браузере адрес `http://127.0.0.1:8000/`, загрузите JPG или PNG и нажмите кнопку распознавания.
Сервис отправит фото в `POST /predict` и покажет ответ модели.
