[![CI Pipeline](https://github.com/qwemiracle1337/ecommerce-automl-ab-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/qwemiracle1337/ecommerce-automl-ab-pipeline/actions/workflows/ci.yml)

# E-Commerce Purchase Prediction: AutoML Retraining & A/B Testing Pipeline

Полный production-ориентированный MLOps-пайплайн для прогнозирования покупки в интернет-магазине: EDA и Feature Engineering, мониторинг сезонного дрифта данных в **Apache Airflow**, автоматический выбор лучшей модели через **PyCaret AutoML** с out-of-fold подбором порога, версионирование и управление стадиями в **MLflow Model Registry** (перевод из `Staging` в `Production`), онлайн A/B-маршрутизация на **FastAPI** и статистическая оценка инкрементального бизнес-эффекта.

**Презентация проекта:** [PDF](docs/presentation/ab_pipeline_presentation.pdf) | [PPTX](docs/presentation/ab_pipeline_presentation.pptx)

### Ключевые результаты
- **Лучшая модель (Production `v2`):** регуляризованная `Logistic Regression` (L2, отобрана PyCaret AutoML из 6 алгоритмов на 26 признаках, out-of-fold порог `0.29`), переведена из `Staging` в `Production` после A/B-теста.
- **Качество на живом A/B-тесте (`3 400` невиденных сессий, `0` дубликатов с train):** `F1 = 0.6753` (`+0.1316` к baseline `v1`), `Recall = 72.2%` (`+27.5 п.п.`, Chi-square `p = 3.47e-13`), `Precision = 63.4%`, `PR-AUC = 0.6879`, `ROC-AUC = 0.8539`.
- **Бизнес-эффект и SLA:** инкрементальная прибыль выросла с `$417` до `$675` на 1 000 сессий (`+62.1%`, Welch's t-test `p = 3.66e-05 < alpha_bonf = 0.0167`, мощность теста `98.5%`, SRM `p = 0.25`), задержка API `p50 = 10.9 мс`.

## Содержание
- [Бизнес-задача и целевые метрики](#бизнес-задача-и-целевые-метрики)
- [Структура репозитория](#структура-репозитория)
- [Датасет, EDA, Feature Engineering и сезонный дрифт](#датасет-eda-feature-engineering-и-сезонный-дрифт)
- [Архитектура системы](#архитектура-системы)
  - [ER-диаграмма хранилищ данных](#er-диаграмма-хранилищ-данных)
  - [Синхронные и асинхронные взаимодействия](#синхронные-и-асинхронные-взаимодействия)
  - [Выбор FastAPI вместо Flask](#выбор-fastapi-вместо-flask)
- [Этапы работы пайплайна и реальные результаты](#этапы-работы-пайплайна-и-реальные-результаты)
  - [1. Мониторинг Data Drift и ветвление в Airflow](#1-мониторинг-data-drift-и-ветвление-в-airflow)
  - [2. AutoML с PyCaret, OOF-подбор порога и трекинг в MLflow](#2-automl-с-pycaret-oof-подбор-порога-и-трекинг-в-mlflow)
  - [3. Регистрация модели в MLflow Model Registry](#3-регистрация-модели-в-mlflow-model-registry)
  - [4. FastAPI A/B-роутер и динамический сплит трафика](#4-fastapi-ab-роутер-и-динамический-сплит-трафика)
  - [5. Результаты A/B-теста, статзначимость и автопромоушен](#5-результаты-ab-теста-статзначимость-и-автопромоушен)
- [Быстрый запуск и воспроизведение](#быстрый-запуск-и-воспроизведение)
- [Тестирование, Poetry и CI/CD](#тестирование-poetry-и-cicd)

## Бизнес-задача и целевые метрики

**Бизнес-цель:** во время сессии пользователя в интернет-магазине в реальном времени оценивать намерение покупки (`Revenue = 1`) для адресного ретаргетинга / персональной коммуникации по горячим сессиям, чтобы увеличивать инкрементальную прибыль кампании и не сливать бюджет на случайных посетителей.

Контроль качества ведётся по трём уровням метрик:
- **Целевые ML-метрики (дисбаланс классов: 15.6% покупок в среднем по году, 10.5% весной и 20.8% в высокий сезон `Sep-Dec`):**
  - **F1-score** (основная бинарная метрика баланса Precision и Recall; порог классификации оптимизируется строго на 5-fold out-of-fold CV).
  - **PR-AUC (Average Precision)** и **ROC-AUC** (качество ранжирования без привязки к порогу).
  - Дополнительно: `Accuracy`, `Precision`, `Recall`, `Confusion Matrix`.
- **Бизнес-метрики (модельная инкрементальная экономика кампании, задаётся в `.env`):**
  - В исходном UCI-датасете нет цен в долларах, поэтому используется прозрачная параметризованная модель инкрементального ретаргетинга (без каннибализации маржи): средняя маржа заказа `$45`, инкрементальный uplift коммуникации `15%` (`$6.75` ожидаемого эффекта на TP), стоимость контакта `$1.50` (`TP = +$5.25`, `FP = -$1.50`, `TN/FN = $0`).
  - **Targeted Conversion Rate (`Precision`):** доля реальных покупателей среди таргетированных сессий.
  - **Buyer Capture Rate (`Recall`):** доля перехваченных покупателей.
  - **Incremental Revenue Impact:** чистая инкрементальная прибыль на сессию и на 1 000 сессий.
  - **User Engagement:** средние `PageValues` и глубина просмотра (`ProductRelated`) в таргетированной аудитории + задержка API (`p50/p95`).
- **Статистическая значимость (`alpha = 0.05`):**
  - **Welch's t-test** для сравнения среднего `Incremental Revenue Impact` на сессию между A и B.
  - **Chi-square test** для сравнения категориальных метрик (охват покупателей и общая точность).

## Структура репозитория

```
ecommerce-automl-ab-pipeline/
├── .github/workflows/
│   └── ci.yml
├── .pre-commit-config.yaml
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── schemas.py
│   ├── api/
│   │   └── routes.py
│   ├── infrastructure/
│   │   └── mlflow_loader.py
│   ├── repositories/
│   │   └── ab_log_repository.py
│   └── services/
│       └── ab_router_service.py
├── dags/
│   └── drift_retrain_ab_dag.py
├── data/
│   ├── raw/
│   └── processed/
├── docker/
│   ├── Dockerfile.airflow
│   ├── Dockerfile.mlflow
│   ├── Dockerfile.router
│   └── init_postgres.sql
├── docs/
│   ├── diagrams/
│   │   └── architecture.drawio
│   ├── images/
│   └── presentation/
│       ├── ab_pipeline_presentation.pdf
│       └── ab_pipeline_presentation.pptx
├── logs/
├── models/
├── notebooks/
│   ├── 01_eda_and_seasonal_drift.ipynb
│   ├── 02_baseline_and_model_experiments.ipynb
│   └── 03_ab_test_analysis.ipynb
├── reports/
├── src/
│   ├── __init__.py
│   ├── ab_testing/
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── metrics.py
│   │   ├── plotting.py
│   │   ├── promotion.py
│   │   ├── runner.py
│   │   └── stats.py
│   ├── config.py
│   ├── data_prep.py
│   ├── drift.py
│   ├── features.py
│   ├── train_baseline.py
│   ├── train_automl.py
│   ├── register_model.py
│   └── ab_simulator.py
├── tests/
│   ├── test_drift.py
│   ├── test_features.py
│   ├── test_router.py
│   └── test_ab_analysis.py
├── .env.example
├── .gitignore
├── docker-compose.yml
├── LICENSE
├── poetry.lock
├── pyproject.toml
└── README.md
```

## Датасет, EDA, Feature Engineering и сезонный дрифт

Перед автоматизацией в Airflow и FastAPI выполнен полный цикл исследования и экспериментов в Jupyter-ноутбуках:
- [notebooks/01_eda_and_seasonal_drift.ipynb](notebooks/01_eda_and_seasonal_drift.ipynb) - аудит пропусков и удаление 125 полных дубликатов до сплита (`0` строк пересечения), анализ выбросов (IQR), асимметрии (`skewness 5.5-7.5`) и `zero-inflation` в `PageValues` (`77.6%` нулей, конверсия `3.9%` при `0` vs `56.3%` при `> 0`), матрица корреляций + VIF, конверсия по номинальным категориям (`TrafficType`, `OS`, `VisitorType`) и сезонный PSI/KS-дрифт.
- [notebooks/02_baseline_and_model_experiments.ipynb](notebooks/02_baseline_and_model_experiments.ipynb) - измерение деградации весеннего бейзлайна в высокий сезон, проверка вклада Feature Engineering, сравнение стратегий борьбы с дисбалансом (`thr=0.50` vs `class_weight="balanced"` vs **OOF CV подбор порога по F1**), PR/ROC-кривые и важность признаков.

Используется открытый датасет [UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (`12 330` сырых сессий, после удаления 125 полных дубликатов `12 205`).

**Единый Feature Engineering (`src/features.py`, одинаковый для train и FastAPI serving):**
- `has_page_values` - бинарный индикатор `PageValues > 0` (главный дискриминантный сигнал, дающий `80.6%` всех покупок).
- `log_page_values`, `log_product_duration`, `log_admin_duration`, `log_info_duration` - `log1p`-сжатие тяжёлых правых хвостов (`skewness 5.6-7.5`).
- `total_pages`, `total_duration`, `product_page_share`, `avg_time_per_product_page`, `bounce_to_exit_ratio` - декорреляция мультиколлинеарных метрик (`BounceRates`/`ExitRates`: `r=0.91`, `VIF ~ 6.0`).
- Номинальные ID (`OperatingSystems`, `Browser`, `Region`, `TrafficType`) и `VisitorType` строго кодируются через `OneHotEncoder(handle_unknown="ignore")`, а не масштабируются как числа.

**Честные сезонные сплиты без утечки (`Month` исключён из фич, пересечение `drift_train` и `ab_holdout` = `0` строк):**

| Сплит | Период | Строк | Доля покупок | Назначение |
|---|---|---:|---:|---|
| `reference_train.csv` | Весна (`Feb, Mar, May`, 80%) | 4 272 | 10.49% | Обучение базовой Model A (`Production v1`, `thr=0.50`) |
| `batch_no_drift.csv` | Весна (`Feb, Mar, May`, 20%) | 1 069 | 10.48% | Контрольный батч без дрифта (`max_psi = 0.0147 <= 0.20`) |
| `batch_drift_train.csv` | Высокий сезон (`Sep-Dec`, 40%) | 2 266 | 20.79% | Сезонный дрифт (`max_psi = 1.7142 > 0.20`), запуск PyCaret AutoML |
| `ab_holdout.csv` | Высокий сезон (`Sep-Dec`, 60%) | 3 400 | 20.76% | Полностью отложенный трафик для живого A/B-теста |

![Помесячная динамика конверсии, глубины просмотра и PageValues](docs/images/eda_seasonal_dynamics.png)

## Архитектура системы

Стек поднимается одной командой через `docker compose up -d --build` из 4 изолированных контейнеров (PostgreSQL 16, MLflow, FastAPI A/B Router, Airflow `LocalExecutor` на Python 3.11). Ниже приведена контейнерная диаграмма в нотации **C4 (Level 2)** (исходник: [architecture.drawio](docs/diagrams/architecture.drawio)):

![C4 Container Diagram: архитектура MLOps-платформы](docs/images/architecture.png)

### ER-диаграмма хранилищ данных

Физическая ER-диаграмма БД A/B-роутера (`PostgreSQL 16`, база `ab_router`, SQLAlchemy Core; в unit-тестах CI используется SQLite) из DBeaver в третьей нормальной форме (**3NF**): 5 доменных таблиц (`users`, `user_sessions`, `model_deployments`, `predictions`, `purchase_feedback`) с одиночными первичными ключами и представлением `v_ab_predictions_flat`:

![ER-диаграмма PostgreSQL ab_router из DBeaver](docs/images/er_diagram.png)

### Синхронные и асинхронные взаимодействия
- **Инференс (`POST /predict`) - синхронный:** сайт ждёт ответ в пределах 10-16 мс во время активной сессии пользователя, чтобы сразу решить, запускать коммуникацию или нет.
- **Логирование A/B-событий - неблокирующее фоновое (`FastAPI BackgroundTasks`):** ответ клиенту возвращается сразу, а запись версии модели, порога, входных фичей, предсказания и latency в PostgreSQL 16 (`ab_router`) и CSV выполняется в фоне.
- **Обновление моделей (от Airflow к FastAPI) - через Webhook (`POST /webhook/reload`):** Airflow сам уведомляет роутер сразу после регистрации новой версии в `Staging`, без polling-трафика и рестарта сервиса.
- **Масштабирование в высоконагруженный продакшен:** при росте нагрузки свыше нескольких сотен RPS фоновая запись из `BackgroundTasks` заменяется на продюсер в брокер сообщений (**Kafka / RabbitMQ / NATS**) с отдельным консюмером в ClickHouse/PostgreSQL без изменения контракта `/predict`.

### Выбор FastAPI вместо Flask
Вместо Flask для A/B-роутера использован **FastAPI** + `Uvicorn`: он полностью реализует все требования к A/B-роутеру (маршрутизация A/B, динамическая смена долей трафика `70/30` / `50/50`, логирование фичей, версии и предсказаний) и дополнительно даёт строгую валидацию входных схем через Pydantic, фоновую запись через `BackgroundTasks` и встроенный Swagger UI (`/docs`).

## Этапы работы пайплайна и реальные результаты

### 1. Мониторинг Data Drift и ветвление в Airflow
DAG `ecommerce_drift_retrain_ab` ([dags/drift_retrain_ab_dag.py](dags/drift_retrain_ab_dag.py)) построен на **TaskFlow API** (`@dag`, `@task`, `@task.branch`, `@daily`, `max_active_runs=1`, `catchup=False`, типизированные `Param`) поверх **PostgreSQL 16 + LocalExecutor**. Между задачами по **XCom** передаются только компактные идентификаторы и ссылки (`max_psi`, `candidate_run_id`, `model_uri`, `decision_threshold`, `version`), а финальные узлы используют явные `TriggerRule`: `pipeline_summary` (`NONE_FAILED_MIN_ONE_SUCCESS`) сводит обе ветки ветвления, `notify_pipeline_failure` (`ONE_FAILED`) служит точкой алертинга при сбое. Задача `check_data_drift` вычисляет PSI и двухвыборочный KS-тест по 10 поведенческим признакам:

- **Сценарий 1 (`run_1_no_drift`, весенний контрольный батч):** `max_psi = 0.0147 <= 0.20`, все KS `p-value >= 0.41`. DAG переходит в `skip_retraining`, переобучение корректно пропускается (`skipped`).
- **Сценарий 2 (`run_2_seasonal_drift`, высокий сезон Sep-Dec):** `max_psi = 1.7142 > 0.20` (`SpecialDay`: `1.7142`, `ProductRelated`: `0.1323` при росте среднего на `+66.5%`, `ProductRelated_Duration`: `0.1182` при росте `+67.1%`, `PageValues`: `+49.7%`), KS-тест фиксирует статистически значимый сдвиг по 9 из 10 признаков (`p < 0.02`, на ключевых фичах `p < 1e-14`). DAG последовательно запускает `train_automl_pycaret`, `register_model_staging`, `notify_router_reload` и `pipeline_summary`.

**Граф и история обоих прогонов DAG в Airflow UI (Grid + Graph):**

![Airflow TaskFlow DAG: Grid и Graph для обоих сценариев](docs/images/airflow_dag.png)

**Сравнение PSI по 10 поведенческим признакам (контрольный батч против высокого сезона):**

![Сравнение PSI по признакам: стабильный батч vs сезонный дрифт](docs/images/drift_psi_comparison.png)

### 2. AutoML с PyCaret, OOF-подбор порога и трекинг в MLflow
Задача `train_automl_pycaret` ([src/train_automl.py](src/train_automl.py)) выполняется в изолированном виртуальном окружении `/opt/ml_venv` внутри контейнера Airflow. Пайплайн PyCaret (`setup(log_experiment=True)`, `compare_models(sort='F1')`, `finalize_model()`, `save_model()`) автоматически сравнил 6 алгоритмов на 5-fold CV (на 26 engineered-признаках из `src/features.py`):

| Алгоритм (PyCaret 5-fold CV, thr=0.50) | Accuracy | AUC | Recall | Precision | F1 | Время (с) |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.8462 | 0.8411 | **0.5455** | 0.6587 | **0.5957** | 0.200 |
| Ada Boost Classifier | 0.8436 | 0.8289 | 0.5273 | 0.6530 | 0.5828 | 0.188 |
| Random Forest Classifier | **0.8468** | **0.8609** | 0.5091 | **0.6743** | 0.5786 | 0.242 |
| Gradient Boosting Classifier | 0.8436 | 0.8594 | 0.5121 | 0.6609 | 0.5756 | 0.426 |
| Light Gradient Boosting Machine | 0.8411 | 0.8361 | 0.5121 | 0.6514 | 0.5724 | 0.142 |
| Extra Trees Classifier | 0.8405 | 0.8545 | 0.5000 | 0.6528 | 0.5658 | 0.184 |

После преобразований признаков (`log1p`, `has_page_values`, OHE номинальных категорий) **регуляризованная Logistic Regression** вышла на 1-е место по CV F1 (`0.5957`), а **5-fold out-of-fold подбор порога** (`tune_oof_f1_threshold`) нашёл оптимальный порог **`0.29`**, подняв OOF CV F1 до **`0.6536`** (`OOF Recall = 0.7091`, `OOF Precision = 0.6062`, `OOF PR-AUC = 0.6274`) без подглядывания в отложенный тест.

![Эксперименты PyCaret и базовой модели в MLflow Tracking UI](docs/images/mlflow_experiments.png)

### 3. Регистрация модели в MLflow Model Registry
- Базовая весенняя модель (`LogisticRegression`, `thr=0.50`) регистрируется как `ecommerce-purchase-model` **v1** в стадии **`Production`**.
- После обнаружения сезонного дрифта задача `register_model_staging` ([src/register_model.py](src/register_model.py)) проверяет quality gate (`OOF F1 >= 0.50`, `CV AUC >= 0.75`), регистрирует победителя PyCaret как **v2**, сохраняет тег `decision_threshold=0.2900` и переводит версию в **`Staging`**.

### 4. FastAPI A/B-роутер и динамический сплит трафика
Сервис [app/main.py](app/main.py) загружает `Production` (вариант **A**) и `Staging` (вариант **B**) вместе с их тегами `decision_threshold` напрямую из MLflow Registry по HTTP (`--serve-artifacts`) и применяет ту же функцию `prepare_model_frame` из `src/features.py`:
- `POST /predict` - синхронное предсказание с детерминированным (`md5(user_id) % 100`) или случайным распределением и асинхронным логированием в PostgreSQL 16 + `logs/ab_predictions.csv`.
- `GET/POST /traffic` - динамическое изменение пропорций трафика без перезапуска сервиса.
- `POST /webhook/reload` - горячая перезагрузка моделей и порогов по webhook от Airflow.
- `POST /feedback`, `POST /feedback/batch` - приём фактических исходов покупок и расчёт инкрементальной прибыли по каждой сессии.
- `GET /health`, `GET /stats` - мониторинг загруженных версий, latency и статистики трафика.

![Swagger UI FastAPI A/B-роутера](docs/images/fastapi_swagger.png)

В ходе живой симуляции ([src/ab_simulator.py](src/ab_simulator.py)) через API прогнан весь отложенный поток из **3 400** невиденных сессий с динамическим переключением трафика на лету:
- **Фаза 1 (Canary 70/30, 680 запросов):** A = 491 (72.2%), B = 189 (27.8%).
- **Фаза 2 (Основной тест 50/50, 2 720 запросов):** A = 1 390 (51.1%), B = 1 330 (48.9%).
- **Итого залогировано и сопоставлено с фактическими покупками:** 3 400 / 3 400 сессий (`A = 1 881`, `B = 1 519`).

### 5. Результаты A/B-теста, статзначимость и автопромоушен

| Метрика | Model A (`Prod v1`, Spring, `thr=0.50`) | Model B (`Staging v2`, Peak + OOF `thr=0.29`) | Разница (B vs A) |
|---|---:|---:|---:|
| Сессий в тесте (`n`) | 1 881 | 1 519 | - |
| Accuracy | 0.8474 | **0.8519** | +0.0045 |
| Precision (Targeted CR) | **0.6923** | 0.6341 | -0.0582 |
| **Recall (Buyer Capture)** | 0.4476 | **0.7222** | **+0.2746 (+27.5 п.п.)** |
| Ошибка I / II рода модели (`FPR` / `FNR`) | 5.1% / 55.2% | 11.3% / **27.8%** | `FNR` снижена вдвое |
| **F1-score (целевая)** | 0.5437 | **0.6753** | **+0.1316** |
| **PR-AUC** | 0.6351 | **0.6879** | **+0.0528** |
| **ROC-AUC** | 0.7989 | **0.8539** | **+0.0550** |
| **Incremental Profit ($ / 1 000 сессий)** | $416.67 | **$675.44** | **+$258.77 (+62.08%)** |
| Avg ProductRelated (таргет-группа) | 27.91 | **63.17** | +35.26 стр. |
| API Latency (p50 / p95) | 10.89 / 15.83 мс | 10.90 / 16.24 мс | стабильно < 17 мс |

**Проверка статистической значимости, контроль ошибок I/II рода и SRM:**
- **Контроль ошибки I рода (FWER):** базовый уровень `alpha = 0.05`, с **поправкой Бонферрони** на 3 одновременных теста `alpha_bonf = 0.0167`.
- **Контроль ошибки II рода и мощность:** для целевой мощности `80%` (`beta = 0.20`) требуется минимум `n >= 753` на группу (фактически `1 881` и `1 519`). **Фактическая мощность теста (`1 - beta`) = `98.52%`** (ошибка II рода `beta = 1.48%`).
- **Проверка SRM (Sample Ratio Mismatch, фаза 50/50):** `1 390` vs `1 330`, `chi2 = 1.3235`, `p = 0.2500 > 0.01` - перекоса сплитера нет.
- **Welch's t-test (Incremental Revenue Impact):** `t = 4.1347`, **`p = 3.66e-05`** (`< 0.0167`), 95% ДИ прироста прибыли **`[+$136; +$381]` на 1 000 сессий** (значимо после поправки Бонферрони).
- **Chi-square test (Buyer Capture / Recall):** `chi2 = 52.9242`, **`p = 3.47e-13`** (`< 0.0167`, значимо после поправки Бонферрони).
- **Chi-square test (общая Accuracy):** `chi2 = 0.0979`, `p = 0.7544` - подтверждает, почему при дисбалансе классов `Accuracy` не отражает реальный прирост качества и прибыли.

**Итоговое решение:** Model B (`v2`) статистически значимо превосходит Model A по F1 (рост с `0.5437` до `0.6753`), PR-AUC (с `0.6351` до `0.6879`), охвату покупателей (с `44.8%` до `72.2%`, `p = 3.47e-13`) и инкрементальной прибыли (`+62.08%`, `p = 3.66e-05`). Пакет [src/ab_testing/](src/ab_testing/runner.py) автоматически перевёл **v2** из **`Staging`** в **`Production`** (архивировав **v1**) и обновил роутер через webhook. Дополнительный разбор динамики трафика, сегментов (`VisitorType`, `Weekend`, `PageValues`), bootstrap 95% ДИ и чувствительности юнит-экономики вынесен в [notebooks/03_ab_test_analysis.ipynb](notebooks/03_ab_test_analysis.ipynb).

**Сравнение ML-метрик и ROC-кривых на живом трафике A/B-теста:**

![Сравнение ML-метрик и ROC-кривых в A/B-тесте](docs/images/ab_metrics_comparison.png)

**Матрицы ошибок и инкрементальный бизнес-эффект на 1 000 сессий:**

![Матрицы ошибок и инкрементальный бизнес-эффект](docs/images/ab_confusion_and_revenue.png)

## Быстрый запуск и воспроизведение

```bash
git clone https://github.com/qwemiracle1337/ecommerce-automl-ab-pipeline.git
cd ecommerce-automl-ab-pipeline
cp .env.example .env

# 1. Поднять стек PostgreSQL + MLflow (:5000) + FastAPI A/B Router (:8000) + Airflow (:8080)
docker compose up -d --build
```

Веб-интерфейсы после запуска:
- **Airflow UI:** `http://localhost:8080` (логин/пароль: `admin` / `admin`)
- **MLflow Tracking & Model Registry:** `http://localhost:5000`
- **FastAPI A/B Router (Swagger UI):** `http://localhost:8000/docs`

Воспроизведение полного сценария от baseline до автопромоушена в `Production`:

```bash
# 2. Подготовить сплиты и зарегистрировать базовую Model A (v1 в Production)
docker exec ecommerce-ab-router python -m src.train_baseline
curl -X POST http://localhost:8000/webhook/reload

# 3. В Airflow UI (http://localhost:8080) включить DAG ecommerce_drift_retrain_ab и запустить:
#    - с конфигом {"batch_mode": "no_drift"} для проверки ветки skip_retraining
#    - с конфигом {"batch_mode": "drift"} для запуска PyCaret AutoML, OOF-порога, MLflow Staging и webhook reload

# 4. Прогнать живой A/B-тест через FastAPI (сплит 70/30, затем 50/50)
docker exec ecommerce-ab-router python -m src.ab_simulator --router-url http://localhost:8000

# 5. Рассчитать метрики, статтесты, графики и перевести победителя v2 в Production
docker exec ecommerce-ab-router python -m src.ab_testing

# Остановка контейнеров
docker compose down
```

## Тестирование, Poetry и CI/CD

Управление зависимостями для локальной разработки и CI зафиксировано через **Poetry** (`pyproject.toml` + `poetry.lock`, Python 3.11), контроль стиля - через **Ruff** и `pre-commit`, автоматическая проверка - через GitHub Actions (`.github/workflows/ci.yml`: `ruff check`, `ruff format --check`, `pytest tests/ -v`, `docker compose config`).

```bash
# Тесты внутри Docker-контейнера (6/6 passed)
docker exec ecommerce-ab-router pytest tests/ -v

# Или локально через Poetry (Python 3.11)
poetry install
poetry run ruff check src app dags tests
poetry run pytest tests/ -v
```
