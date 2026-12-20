# Прогноз цены аренды Airbnb в Лондоне

Проект по курсу MLOps НИУ ВШЭ. Задача регрессии — предсказать указанную в объявлении цену за ночь в фунтах стерлингов. Целевая колонка — `price`.

## Данные

Используем подготовленные данные Inside Airbnb из `s3://mlops26-course-bucket/prepared/listings.csv`. В файле 20 151 строка и 13 колонок. Каждая строка описывает объявление на дату снимка `snapshot_date`. В файле есть снимки за март, июнь и сентябрь 2026 года, и один `listing_id` может встречаться в нескольких снимках.

Среди признаков есть координаты и район, тип жилья и комнаты, вместимость, количество спален, кроватей и ванных комнат, а также минимальный срок аренды.

## Структура проекта

- `README.md` — описание проекта и инструкции по запуску.
- `requirements.txt` — зависимости Python для ноутбуков, обучения и API.
- `requirements-mlflow.txt` — зависимости для запуска экспериментов с MLflow.
- `requirements-test.txt` — зависимости для запуска тестов.
- `.gitignore` — правила для локального окружения, секретов, данных и артефактов.
- `notebooks/01_training.ipynb` — обучение и оценка модели.
- `notebooks/02_pipeline.ipynb` — обучение, сохранение и загрузка sklearn Pipeline.
- `notebooks/03_mlflow.ipynb` — сравнение двух конфигураций модели в MLflow.
- `train.py` — пакетное обучение и сохранение пайплайна.
- `api.py` — FastAPI-приложение с `POST /predict`.
- `Dockerfile.train` и `Dockerfile.api` — образы обучения и API.
- `compose.yaml` — сервисы `train` и `api` с общим томом для модели.
- `tests/` — тесты чтения данных, пайплайна и API.

## Запуск

В корне репозитория создайте виртуальное окружение и установите зависимости.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Для доступа к Yandex Object Storage возьмите ключи из чата курса и задайте их в терминале, из которого будете запускать Python или Jupyter.

```bash
export AWS_ACCESS_KEY_ID='<ключ доступа>'
export AWS_SECRET_ACCESS_KEY='<секретный ключ>'
```

Проверьте доступ к данным, прочитав CSV напрямую из бакета.

```bash
python - <<'PY'
import boto3
import pandas as pd

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    region_name="ru-central1",
)
response = s3.get_object(Bucket="mlops26-course-bucket", Key="prepared/listings.csv")
with response["Body"] as body:
    listings = pd.read_csv(body)

print(listings.shape)
print(listings["snapshot_date"].value_counts().sort_index())
PY
```

Ожидаемый размер таблицы — `(20151, 13)`.

## Обучение и оценка

Откройте `notebooks/01_training.ipynb` в VS Code, выберите ядро из `.venv` и запустите все ячейки сверху вниз. Запускайте VS Code из терминала с настроенными переменными `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`, чтобы ядро их унаследовало. Ноутбук считывает данные напрямую из S3.

Модель обучается на мартовском снимке. Июнь используется для валидации, сентябрь — для теста. Каждое объявление попадает в выборку по дате первого появления, поэтому валидация и тест измеряют качество прогноза для новых объявлений. Ноутбук сравнивает случайный лес с прогнозом по медиане и выводит MAE и RMSE в фунтах.

## Сохранение и загрузка пайплайна

С теми же настройками окружения откройте `notebooks/02_pipeline.ipynb` и запустите все ячейки. Ноутбук читает данные из S3, обучает единый `sklearn Pipeline` и сохраняет его в `artifacts/model.pkl` в корне проекта. Последняя ячейка загружает этот файл и проверяет, что прогнозы на исходных признаках совпадают с прогнозами до сохранения. Файл модели создаётся локально и исключён из Git.

## Пакетное обучение в Docker

Запустите Docker и задайте `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` в терминале по инструкции выше. Из корня репозитория запустите сервис `train`.

```bash
docker compose up --build --exit-code-from train train
```

Скрипт загружает датасет из S3, обучает пайплайн, печатает MAE и RMSE для валидации и теста и сохраняет `/artifacts/model.pkl` в именованный volume `model_artifacts`. После успешного обучения контейнер завершается с кодом `0`. Для доступа к другому S3 можно задать `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_KEY` и `AWS_DEFAULT_REGION` перед запуском. По умолчанию используются настройки бакета курса.

Проверить, что модель сохранилась после завершения контейнера, можно из нового контейнера с тем же volume.

```bash
docker compose run --rm --no-deps train ls -lh /artifacts/model.pkl
```

## Запуск обучения и API

Убедитесь, что Docker запущен и ключи S3 заданы в терминале. Из корня репозитория выполните команду.

```bash
docker compose up --build
```

Compose запускает `api` после успешного завершения `train`. При старте API загружает модель из общего тома. Документация с формой для запроса доступна по адресу `http://127.0.0.1:8000/docs`.

В другом терминале отправьте пример объявления.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 51.50,
    "longitude": -0.12,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

В ответе `price_gbp` содержит прогноз цены за ночь в фунтах. Поля `bathrooms`, `bedrooms`, `beds` и `minimum_nights` можно пропустить или передать как `null`. Пайплайн заполнит пропуски медианами из обучающей выборки.

Для остановки сервисов нажмите `Ctrl+C` и выполните `docker compose down`. Том с моделью сохранится.

## Эксперименты с MLflow

Активируйте `.venv` и установите зависимости для этого ноутбука.

```bash
python -m pip install -r requirements-mlflow.txt
```

Задайте ключи S3 по инструкции выше и запустите все ячейки `notebooks/03_mlflow.ipynb` в ядре из `.venv`. Ноутбук обучает две версии случайного леса с разной максимальной глубиной. MLflow сохраняет гиперпараметры, MAE и RMSE для валидации и теста, а также `model.pkl` каждого запуска. Таблица сравнения отсортирована по MAE на валидации.

База SQLite и модели запусков находятся в `artifacts/mlflow/`. Ноутбук работает напрямую с этим локальным хранилищем. Отдельный сервер MLflow для запуска не требуется.

## Тестирование

Активируйте `.venv` и выполните команды из корня проекта.

```bash
python -m pip install -r requirements-test.txt
pytest
```

Тесты подменяют S3 и используют пять синтетических строк. Пайплайн обучается на двух строках. Для проверки `POST /predict` встроенный `TestClient` запускает FastAPI и загружает модель из временного файла.

GitHub Actions запускает эти тесты при `push` и `pull_request` на Ubuntu с Python 3.11. Результаты видны во вкладке **Actions → Tests**, а для PR ещё и во вкладке **Checks**.
