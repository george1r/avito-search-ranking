# Ранжирование объявлений

Модель сортирует объявления внутри поисковой выдачи по прогнозу релевантности. В ансамбле семь моделей CatBoost. Они используют pCTR, характеристики объявления, историю просмотров и сходство запроса с заголовком. Качество оценивается по NDCG@10 на временных фолдах.

Готовый результат — [submission-top10.txt](submissions/improvement/submission-top10.txt).

## Запуск

Нужен Python 3.13. Выполните из корня репозитория.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.deliver_champion --verify-only
```

Команда `--verify-only` проверяет сохранённые модели и файл результата без исходных данных.

Чтобы заново получить прогноз, положите `train.csv.gz`, `test.csv.gz`, `sample_submission.csv`, `packed_sample_submission.csv` и `pack_submission.py` в `data/raw/`.

```bash
python -m src.deliver_champion --build-cache --output replay --require-byte-match
```

Прогноз выполняется на CPU. Файлы `submission.csv` и `submission-top10.txt` появятся в `replay/`. При повторном запуске можно убрать `--build-cache` и использовать готовые признаки из `data/processed/`.
