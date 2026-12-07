# vla-adaptive-replanning

**Стоит ли адаптивное перепланирование того на маленькой VLA?** Исследовательский проект про
SmolVLA (450M) на бенчмарке LIBERO: как частота перепланирования (сколько действий из
предсказанного чанка исполнять до следующего вызова модели) влияет на успех и стоимость, и какие
сигналы «когда перепланировать» без обучения окупаются, если считать **реальную** задержку
на доступном железе (T4, Mac M3), а не только число вызовов модели.

Весь проект рассчитан на бесплатные ресурсы: Kaggle (GPU T4), Colab и Mac для анализа.

## Главный результат на сейчас (эксперимент 001)

`HuggingFaceVLA/smolvla_libero`, набор `libero_object`, 10 задач × 5 эпизодов на каждую точку:

| n_action_steps | успех | 95% CI | вызовов VLA / эпизод | сек на успешный эпизод |
|---:|---:|---:|---:|---:|
| 5  | **84%** | 72–92 | 33.7 | **83** |
| 10 | 72% | 58–83 | 18.6 | 87 |
| 25 | 56% | 42–69 | 8.7 | 103 |
| 50 | 24% | 14–37 | 5.4 | 275 |

![pareto](results/001_libero_object_chunk_sweep/pareto_libero_object.png)

- Успех монотонно растёт с частотой перепланирования; неудачи — это «зависания» до лимита 280 шагов.
- Время прогона хорошо описывается формулой ≈ **0.24 с × шаг среды + 0.79 с × вызов модели**
  (ошибка < 1.1%). Основная доля времени уходит на симулятор, поэтому частое перепланирование
  почти бесплатно по общему времени и самое выгодное по «цене успеха».
- Выбор n под задачу на 20 отложенных эпизодах дал 75% успеха при 17 вызовах на эпизод.
  Фиксированное n=5 на тех же эпизодах дало 80% при 35 вызовах (`analyze oracle`).

Подробности и выводы: [`docs/experiments.md`](docs/experiments.md) ·
план: [`docs/plan.md`](docs/plan.md) · близкие работы: [`docs/related_work.md`](docs/related_work.md).

## Следующий прогон на Kaggle

Пилот **002** проверяет, помогает ли перепланирование после команды открыть или закрыть
захват. SmolVLA сравнивается на одних начальных состояниях с фиксированными горизонтами
`n ∈ {1, 3, 5, 10}` и со случайным горизонтом, откалиброванным на других состояниях.
Готовый ноутбук — [`notebooks/kaggle_002_replanning_pilot.ipynb`](notebooks/kaggle_002_replanning_pilot.ipynb).
Протокол и формат результатов описаны в [журнале](docs/experiments.md#002--пилот-перепланирования-по-команде-захвата).

## Структура

```
vla_replan/
  render.py     # выбор бэкенда рендеринга MuJoCo (EGL -> OSMesa)
  sweep.py      # прогон lerobot-eval для нескольких n_action_steps (возобновляемый)
  analyze.py    # длины эпизодов по видео, вызовы модели, модель времени, графики
  loop.py       # исполнение чанка и измерения по эпизоду
  lerobot_rollout.py  # подключение SmolVLA и LIBERO через процессоры LeRobot
  pilot.py      # прогоны 002, возобновление и парные сравнения
notebooks/
  kaggle_002_replanning_pilot.ipynb  # пилот адаптивного горизонта
  kaggle_run.ipynb                   # запуск экспериментов на Kaggle
  legacy_001_standalone_sweep.ipynb  # исходный ноутбук, которым получен эксперимент 001
results/<NNN_имя>/                   # компактные результаты (CSV, JSON, PNG); видео не храним
docs/                                # план и журнал экспериментов
tests/
```

## Как запускать

**Пилот 002 (Linux + GPU, Python 3.12+):** откройте ноутбук пилота или запустите:

```bash
pip install "lerobot[smolvla,libero]==0.6.1" -r requirements.txt
python -m vla_replan.pilot --out results/002_replanning_pilot
```

**Фиксированный sweep по протоколу 001:** откройте `notebooks/kaggle_run.ipynb` или запустите:

```bash
pip install "lerobot[smolvla,libero]" -r requirements.txt
python -m vla_replan.sweep --out runs/fixed_sweep --suite libero_object --n 5 10 25 50 --episodes 5
python -m vla_replan.analyze extract runs/fixed_sweep results/fixed_sweep
```

**Анализ (где угодно, в т.ч. Mac):**

```bash
pip install -r requirements.txt
python -m vla_replan.analyze report results/001_libero_object_chunk_sweep
python -m vla_replan.analyze oracle results/001_libero_object_chunk_sweep --select-episodes 3
pytest -q
```

## Соглашения

- Каждый эксперимент — отдельная папка `results/NNN_короткое_имя/` и запись в `docs/experiments.md`.
- В git идут только компактные артефакты: `episodes.csv` (по эпизоду на строку),
  `runs.csv`, `summary.csv`, `per_task.csv`, `time_model.json`, графики и `raw/*/eval_info.json`.
- Длина эпизода восстанавливается по числу кадров видео, поэтому видео удаляются
  только **после** `analyze extract`.
