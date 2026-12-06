# Прогноз цены аренды Airbnb в Лондоне

Проект по курсу MLOps НИУ ВШЭ. Задача регрессии — предсказать указанную в объявлении цену за ночь в фунтах стерлингов. Целевая колонка — `price`.

## Данные

Используем подготовленные данные Inside Airbnb из `s3://mlops26-course-bucket/prepared/listings.csv`. В файле 20 151 строка и 13 колонок. Каждая строка описывает объявление на дату снимка `snapshot_date`. В файле есть снимки за март, июнь и сентябрь 2026 года, и один `listing_id` может встречаться в нескольких снимках.

Среди признаков есть координаты и район, тип жилья и комнаты, вместимость, количество спален, кроватей и ванных комнат, а также минимальный срок аренды.

## Структура проекта

- `README.md` — описание проекта и инструкции по запуску.
- `requirements.txt` — зависимости Python для чтения данных.
- `.gitignore` — правила для локального окружения, секретов, данных и артефактов.

Ноутбуки обучения и пайплайна будут в `notebooks/`. Скрипты пакетного обучения и API, Dockerfile и `compose.yaml` появятся в корне проекта на следующих этапах.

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
