# Практика №2. Параметры обучения PandaPickCube

**Карачарова Алина, МАИ**

## Цель работы

Проверить, как параметры обучения влияют на награду и поведение робота Franka Panda. Я использовала MuJoCo Playground и алгоритм PPO (RSL-RL), провела пять экспериментов и сравнила их с исходным запуском.

## Поиск параметров

| Параметр | Файл / способ доступа | Ключ / флаг | Значение по умолчанию |
|---|---|---|---|
| `num_envs` | `train.py` → `device_utils.py` | `--num_envs` (`NUM_ENVS` в Colab) | 4096 на GPU, 64 на CPU/MPS |
| `learning_rate` | `config.py` → `manipulation_params.rsl_rl_config(ENV_NAME)` | `cfg_dict["algorithm"]["learning_rate"]` | 0.001 (начальное значение) |
| `max_iters` | `train.py`, argparse | `--max_iters` (`MAX_ITERS` в Colab) | 1001 |
| `gripper_box` | `pick.py` в Playground → `registry.get_default_config(ENV_NAME)` | `env_cfg.reward_config.scales.gripper_box` | 4.0 |

`num_envs` определяет количество параллельных сред; `learning_rate` — шаг обновления весов политики; `max_iters` — длительность обучения; `gripper_box` — вес награды за приближение захвата к кубу.

## Условия обучения

Работала в Google Colab на Tesla T4 (Python 3.12). Из-за ограничений ресурсов во всех пяти экспериментах использовала 1024 среды вместо 4096. В каждом опыте меняла только один параметр относительно baseline. Начальный learning_rate = 0.001, seed обучения = 1.

`mean_reward` — последнее значение средней награды обучения в TensorBoard. SR — число успешных эпизодов из 10 (seed 42–51): в конце эпизода куб должен находиться на расстоянии менее 0.05 м от цели. Время указано без инференса.

## Сводная таблица наблюдений

| Эксперимент | Изменение в коде / настройки Colab | Команда запуска | mean_reward | SR | Время, с | Δ mean_reward | Δ SR, п.п. | Поведение |
|---|---|---|---:|---:|---:|---:|---:|---|
| `baseline` | `NUM_ENVS = 1024` (общая настройка) | | 691.24 | 0/10 | 1564.4 | — | — | Рука опускается к кубу, но не поднимает его и не переносит к цели. |
| `max_iters_500` | `MAX_ITERS = 500` | | 693.17 | 0/10 | 856.8 | +1.93 | +0 | Рука приближается к кубу; успешного захвата и переноса нет. Поведение похоже на baseline. |
| `box_target_strong` | `env_cfg.reward_config.scales.box_target = 40.0` | | 945.25 | 0/10 | 1544.6 | +254.01 | +0 | Рука тянется к кубу, но куб остаётся на поверхности. Доставка не выполняется. |
| `qpos_strong` | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | | 4527.69 | 0/10 | 1388.1 | +3836.45 | +0 | Рука почти неподвижна, сохраняет исходную позу; к кубу не подходит. |
| `gripper_box_zero` | `env_cfg.reward_config.scales.gripper_box = 0.0` | | 82.13 | 0/10 | 1385.4 | -609.11 | +0 | Рука почти не двигается, подход и захват куба не выполняются. |

Столбец команд оставлен пустым для варианта Colab. Фактические команды сохранены в `results/evidence/*/command.txt`. Δ SR — разность в процентных пунктах.

## Графики

![Кривые обучения](results/learning_curves.png)

![Доля успешных эпизодов](results/success_rate.png)

## Вывод

Уменьшение числа итераций сократило время обучения на 45.2%, почти не изменив награду. При усилении `box_target` награда выросла, но робот не освоил перенос куба. При усилении `robot_target_qpos` награда стала максимальной, хотя рука почти не двигалась. В самостоятельном эксперименте отключила `gripper_box`: награда снизилась, а SR остался равен нулю. По SR все модели показали одинаковый результат, поэтому выделить лучшую нельзя. При изменении весов награды её абсолютные значения не показывают, какая модель лучше выполняет задачу.

Отдельно проверила нормализацию наблюдений, 2048 сред и полный сброс среды. Эти изменения также не дали ненулевого SR. Точную причину установить не удалось.

## Материалы

- [Анализ пяти экспериментов и проверка гипотезы](results/REPORT.md)
- [Дополнительные проверки baseline](results/additional_baseline/README.md)
- [Таблица результатов CSV](results/comparison.csv)
- [Исходные значения параметров](results/default_parameters.json)
- [Ноутбук Colab](Practice_2_Colab_1024.ipynb)

| Эксперимент | Видео (первые два эпизода) | Метрики инференса |
|---|---|---|
| `baseline` | [MP4](results/evidence/baseline/preview.mp4) | [JSON](results/evidence/baseline/evaluation.json) |
| `max_iters_500` | [MP4](results/evidence/max_iters_500/preview.mp4) | [JSON](results/evidence/max_iters_500/evaluation.json) |
| `box_target_strong` | [MP4](results/evidence/box_target_strong/preview.mp4) | [JSON](results/evidence/box_target_strong/evaluation.json) |
| `qpos_strong` | [MP4](results/evidence/qpos_strong/preview.mp4) | [JSON](results/evidence/qpos_strong/evaluation.json) |
| `gripper_box_zero` | [MP4](results/evidence/gripper_box_zero/preview.mp4) | [JSON](results/evidence/gripper_box_zero/evaluation.json) |

В `results/evidence/` также находятся журналы, конфигурации, файлы TensorBoard и команды запуска.

## Как запустить

Открыть `Practice_2_Colab_1024.ipynb` в Google Colab, выбрать GPU и выполнить ячейки по порядку. Ноутбук содержит исходники и устанавливает необходимые библиотеки. Для нового исследования использовать отдельную рабочую папку. Чекпоинты сохраняются каждые 50 итераций на Google Drive.

Ноутбук является шаблоном воспроизведения; фактические результаты сохранены в `results/`. Веса `.pt` в архив не входят. Для повторного инференса нужны сохранённые на Drive веса или новое обучение.

Основные файлы: `config.py` — параметры PPO, `train.py` — обучение, `inference.py` и `evaluate.py` — инференс и оценка, `experiments.py` — план опытов, `run_experiment.py` — их запуск, `summarize.py` — сбор результатов.

Исходный проект курса: [ap-physicalai-1](https://git.sourcecraft.dev/practicum/ap-physicalai-1). Версии библиотек указаны в `requirements-colab.txt`.
