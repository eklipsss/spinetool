# Карта ML-кода проекта

Где в репозитории реализованы модели генерации ветви дендрита с шипиками: нейросетевые генераторы формы шипика (MoGen, VAE, VN + FoldingNet), статистические модели ствола и шипиков (T0, P0, P1) и их связь с веб-приложением. Пути даны от корня репозитория.

Общая постановка: $p(T, P, S \mid C, L)$ раскладывается на ствол $T$ (модуль T), число и положения шипиков $P$ (модуль P) и форму каждого шипика $S$ (модуль S), затем ветвь собирается в одну замкнутую сетку.

## 1. Модуль S: нейросетевые генераторы формы шипика

Всё в `src/neuron_model/spine_generation/`.

### 1.1. MoGen (Flow Matching по облаку точек) — модели A, v3, v4

`src/neuron_model/spine_generation/models/spine_mogen/`

| Файл | Что внутри |
| --- | --- |
| `pointinfinity.py` | архитектура PointInfinity (трансформер по облаку 8192 точек: kNN-признаки, латентные токены, внимание с q/k-нормализацией), порт с JAX на PyTorch |
| `weights.py` | конвертация предобученных весов `mouse_mixed` из Flax (Orbax) в PyTorch |
| `flow.py` | Flow Matching: $x_t = (1-t)x_0 + t x_1$, цель $x_1 - x_0$, расписание `mogen_cosine`, решатель средней точки, classifier-free guidance, штраф на размер (`size_penalty_loss`) |
| `train.py` | построение модели (предобученная / случайная инициализация, расширение входа условий), функция потерь, группы параметров с отдельной скоростью обучения для слоя условий |
| `infer.py` | генерация облаков (`generate_point_clouds`) и перевод облака в сетку (`pointcloud_to_mesh`: нормали → Screened Poisson → постобработка) |

Условия генерации (вид, тип клетки, компартмент, подробный тип): `src/neuron_model/spine_generation/conditioning.py` (`ConditionEncoder`: блочный one-hot, пропуск блоков при обучении).

Конфиги: `configs/neuron-model/mogen/`: `pretrained_finetune.yaml` (A), `scratch_*.yaml` (B), `conditional_v2.yaml`, `conditional_v3.yaml`, `conditional_v4_h01.yaml` (v4: + вид), `a_full*.yaml` (A на полном train и штраф размера, цепочка AQ), `_common.yaml` (`coord_scale` и общие параметры).

Скрипты: `scripts/neuron_model/train_mogen.py`, `generate_mogen.py`, `reconstruct_mogen_poisson.py`, `check_condition_use.py`, а также `download_mogen_checkpoint.py`, `export_mogen_weights.py`, `check_mogen_parity.py` (проверка численной эквивалентности порта).

### 1.2. VAE (PointNeXt → латент → SIREN-SDF → Marching Cubes) — модель C

`src/neuron_model/spine_generation/models/spine_vae/`

| Файл | Что внутри |
| --- | --- |
| `pointnext_encoder.py` | энкодер PointNeXt по облаку с нормалями |
| `latent.py` | латентная голова: $\mu$, $\log\sigma^2$, репараметризация, нормировка $\mu$ по пакету |
| `siren_sdf_decoder.py` | декодер SIREN: $(x, z) \mapsto$ SDF |
| `losses.py` | SDF (L1 с усечением), KL с разогревом, eikonal, normal, дальнее поле |
| `model.py`, `train.py` | сборка модели и функция потерь для общего цикла обучения |
| `generate.py` | SDF на сетке → Marching Cubes → сетка |
| `latent_prior.py` | обученный prior над кодами (гауссиана, смеси, нормализующий поток RealNVP), анализ латента |
| `autodecoder.py`, `decoder_study.py` | совместное дообучение декодера и кодов, подбор кодов при замороженном декодере (диагностика) |

Конфиги: `configs/neuron-model/vae/` (`reg.yaml` — рабочий рецепт). Скрипты: `train_vae.py`, `generate_vae.py`, `fit_latent_prior.py`, `fit_vae_codes.py`, `diagnose_vae.py`, `analyze_vae_latent.py`, `compare_vae_decoders.py`. История модели: `docs/neuron-model/methods/vae-history.md`.

### 1.3. VN + FoldingNet + поток — модель сравнения

`src/neuron_model/spine_generation/models/spine_foldnet/` (`vn.py` — слои Vector Neurons, `model.py` — автокодировщик FoldingNet, `train.py`); конфиги `configs/neuron-model/vn_foldingnet/`, скрипты `train_vn_foldingnet.py`, `generate_vn_foldingnet.py`.

### 1.4. Общая инфраструктура обучения

| Путь | Что внутри |
| --- | --- |
| `spine_generation/experiment/` | конфиги с наследованием (`config.py`), папка запуска (`run.py`), контрольные точки (`checkpoint.py`), общий цикл обучения (`loop.py`: EMA, накопление градиента, клиппинг, расписание), сиды, журналы метрик |
| `spine_generation/data/` | индекс шипиков из манифеста предобработки (`index.py`), групповое разбиение по нейронам (`splits.py`), датасеты облаков и SDF (`datasets.py`), замороженная рамка (`bbox.py`) |
| `spine_generation/reconstruction/` | оценка нормалей, Screened Poisson (`pymeshlab`), Marching Cubes, постобработка и проверка валидности сетки, калибровка реконструкции |
| `scripts/neuron_model/build_splits.py`, `merge_splits.py`, `cache_subset.py`, `build_bbox.py` | разбиения train / val / test и локальный кэш обучающих данных |
| `scripts/neuron_model/eval_training_curves.py` | кривые потерь train и val по сохранённым контрольным точкам |

### 1.5. Оценка генераторов

`src/neuron_model/spine_generation/evaluation/` и скрипты в `scripts/neuron_model/`:

| Что проверяется | Код |
| --- | --- |
| морфометрики сгенерированных сеток, поиск основания шипика | `morphometrics.py`, `attachment.py`, `src/neuron_model/spine_morphometrics.py` |
| распределения (W₁, KS, энергетическое расстояние, MMD), облака (MMD-CD, COV-CD, 1-NNA), разнообразие, запоминание (DCR) | `distribution_metrics.py`, `point_cloud_metrics.py`, `diversity.py`, `memorization.py` |
| классификатор «реальный / сгенерированный» и его абляция | `classifier.py`, `classifier_ablation.py` |
| пол цепочки (реальные шипики через ту же реконструкцию), бутстрэп по нейронам | `real_controls.py`, `bootstrap.py`, `paired_bootstrap.py` |
| условная генерация (различия типов, эквивалентность внутри типа, доза guidance) | `conditional_tests.py`, `condition_effects.py`, `morphology_by_condition.py` |
| отбор по отношению плотностей | `density_ratio.py` |
| общий протокол | `scripts/neuron_model/evaluate_generators.py`, `conditional_generation_report.py`, `ks_spine_models.py`, `make_real_controls.py` |

## 2. Модули T и P: статистические модели ствола и шипиков

| Путь | Что внутри |
| --- | --- |
| `src/neuron_model/trunk_generation/models/t0_statistical.py` | T0: профиль радиуса (смесь экспертов `parabola_mix`, EM; эффекты нейрона), остаток радиуса |
| `src/neuron_model/trunk_generation/models/direction_ms.py`, `direction_functional.py`, `radius.py` | изгиб центральной линии (многомасштабная модель наклона, подгонка по функционалам методом симулированных квантилей), многомасштабный остаток радиуса |
| `src/neuron_model/trunk_generation/generate.py`, `constraints.py`, `fit.py` | генерация с геометрическими проверками, обучение и оценка |
| `src/neuron_model/placement_generation/models/count.py` | P0: число шипиков (Пуассон / NB / ZINB, случайный эффект нейрона, подтипы) |
| `src/neuron_model/placement_generation/models/position.py`, `interaction.py` | положения: неоднородная плотность; P1 — процесс Штрауса с двумя кольцами отталкивания |
| `scripts/neuron_model/fit_t0.py`, `fit_p0.py`, `fit_p1.py`, `generate_tp.py`, `cv_tp_neurons.py` | обучение, генерация, кросс-валидация по нейронам |

## 3. Сборка ветви

`src/neuron_model/branch_assembly/`: `assemble.py` (посадка шипика на ствол, булево объединение Manifold), `selection.py` (выбор шипика по радиусу ствола: регрессия размера основания), `evaluate.py` (оценка собранных ветвей).

## 4. Веб-приложение: где вызываются модели

Номера строк сверены 30.11.2026. Если файлы будут меняться, перед защитой номера стоит перепроверить.

### 4.1. Какие модели относятся к ML

Весь генератор обучен на данных, но модели разного рода. Ствол (T0), число шипиков (P0) и их положения (P1) — вероятностные модели, обученные статистическими методами:

- T0 — смесь экспертов для радиуса, обученная EM, и модель изгиба, подогнанная методом симулированных квантилей;
- P0 — ZINB со случайным эффектом нейрона, обученная по максимальному правдоподобию;
- P1 — процесс Штрауса, подогнанный по псевдоправдоподобию.

Параметры этих моделей оцениваются по данным, варианты выбираются по проверочной части и кросс-валидации по нейронам. Нейросетей среди них нет. Форма шипика (S) — глубокая генеративная модель: условный flow matching (MoGen).

### 4.2. Загрузка обученных моделей при старте сервера

[`ModelBundle.load`, bundle.py:291](../../../src/neuron_model/webapp/bundle.py#L291):

| Строка | Что загружается |
| --- | --- |
| [bundle.py:301](../../../src/neuron_model/webapp/bundle.py#L301) | `ContextSelector` — регрессия размера основания шипика по радиусу ствола |
| [bundle.py:305](../../../src/neuron_model/webapp/bundle.py#L305) | P0 (число шипиков) и P1 (положения): `load_p0_bundle` |
| [bundle.py:308](../../../src/neuron_model/webapp/bundle.py#L308) | T0 (ствол): `T0Model.load` |

### 4.3. Выбор источника форм шипиков

| Строка | Что происходит |
| --- | --- |
| [engine.py:265–271](../../../src/neuron_model/webapp/engine.py#L265-L271) | `BranchGenerator.__init__`: по умолчанию библиотека (`LibrarySpineSource`) |
| [engine.py:269](../../../src/neuron_model/webapp/engine.py#L269) | комментарий с альтернативным вызовом живой генерации (`LiveSpineSource`) |
| [server.py:113](../../../src/neuron_model/webapp/server.py#L113) | сервер создаёт `LiveSpineSource`, если запущен с `--spine-source live --mogen-run <запуск>` |

### 4.4. Генерация одной ветви: `BranchGenerator.generate`

Метод начинается на [engine.py:348](../../../src/neuron_model/webapp/engine.py#L348) и выполняется на каждый запрос.

| Строка | Что происходит | Куда ведёт |
| --- | --- | --- |
| [354](../../../src/neuron_model/webapp/engine.py#L354) | зерно запроса делится на 4 независимых потока: ствол, число, положения, сборка | |
| [360](../../../src/neuron_model/webapp/engine.py#L360) | **модель T0**: выборка ствола по условиям запроса с геометрическими проверками | [generate.py:52](../../../src/neuron_model/trunk_generation/generate.py#L52) → `T0Model.sample`, [t0_statistical.py:884](../../../src/neuron_model/trunk_generation/models/t0_statistical.py#L884) |
| [369](../../../src/neuron_model/webapp/engine.py#L369) | признаки для P0 из сгенерированного ствола: длина, радиус, площадь, расстояние до сомы | |
| [370](../../../src/neuron_model/webapp/engine.py#L370) | матрица дизайна P0: вид, тип клетки, компартмент… | |
| [371](../../../src/neuron_model/webapp/engine.py#L371) | **модель P0**: выборка числа шипиков | `CountModel.sample`, [count.py:261](../../../src/neuron_model/placement_generation/models/count.py#L261) |
| [377](../../../src/neuron_model/webapp/engine.py#L377) | **модель P1**: положения и углы шипиков | [generate.py:72](../../../src/neuron_model/placement_generation/generate.py#L72) → процесс Штрауса, [interaction.py:449](../../../src/neuron_model/placement_generation/models/interaction.py#L449) |
| [384](../../../src/neuron_model/webapp/engine.py#L384) | **модуль S**: пул форм шипиков для условия запроса | разделы 4.5 и 4.6 |
| [388](../../../src/neuron_model/webapp/engine.py#L388) | сборка ветви; для каждого положения шипик выбирается с весом по радиусу ствола | [assemble.py:245](../../../src/neuron_model/branch_assembly/assemble.py#L245) → [selection.py:110](../../../src/neuron_model/branch_assembly/selection.py#L110) |

После строки 388 идут только подсчёт метрик и формирование ответа.

### 4.5. Модуль S, вариант по умолчанию: `LibrarySpineSource`

Библиотека сеток заранее сгенерирована условными MoGen: v3 для мыши, v4 для человека.

| Строка | Что происходит |
| --- | --- |
| [engine.py:101](../../../src/neuron_model/webapp/engine.py#L101) | выбор библиотеки по условию запроса (вид / тип клетки) |
| [engine.py:98](../../../src/neuron_model/webapp/engine.py#L98) | выбор шипика с весом по обученной регрессии размера основания |

### 4.6. Модуль S, живая генерация нейросетью: `LiveSpineSource`

Включается флагом `run_webapp.py --spine-source live --mogen-run <запуск>`. Нужны GPU и `pymeshlab`, поэтому режим доступен только на Windows. На настоящем чекпоинте этот режим ещё не запускался, проверен только тестом с заглушками (`test_live_spine_source_feeds_the_assembly`).

| Строка | Что происходит |
| --- | --- |
| [engine.py:157](../../../src/neuron_model/webapp/engine.py#L157) | загрузка весов обученного MoGen (EMA) |
| [engine.py:179](../../../src/neuron_model/webapp/engine.py#L179) | условие запроса (вид, тип клетки) → вектор условия, [conditioning.py:102](../../../src/neuron_model/spine_generation/conditioning.py#L102) |
| [engine.py:183](../../../src/neuron_model/webapp/engine.py#L183) | **инференс нейросети**: flow matching из шума в облако точек с усилением условия, [infer.py:23](../../../src/neuron_model/spine_generation/models/spine_mogen/infer.py#L23) |
| [engine.py:190](../../../src/neuron_model/webapp/engine.py#L190) | облако → нормали → поверхность Screened Poisson, [infer.py:67](../../../src/neuron_model/spine_generation/models/spine_mogen/infer.py#L67) |
| [engine.py:196](../../../src/neuron_model/webapp/engine.py#L196) | проверка сеток и морфометрики, как у библиотеки |

Сама нейросеть:

- архитектура — класс `PointInfinity`, [pointinfinity.py:226](../../../src/neuron_model/spine_generation/models/spine_mogen/pointinfinity.py#L226);
- шаг сэмплирования ОДУ — `sample_midpoint`, [flow.py:127](../../../src/neuron_model/spine_generation/models/spine_mogen/flow.py#L127).

### 4.7. Остальные части приложения

Набор моделей собирает [bundle.py](../../../src/neuron_model/webapp/bundle.py) (скрипт `scripts/neuron_model/build_webapp_bundle.py`). Сервер — [server.py](../../../src/neuron_model/webapp/server.py) (FastAPI). Страница — [static/](../../../src/neuron_model/webapp/static).
