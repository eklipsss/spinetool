# Как запустить веб-приложение генератора ветвей на Windows-машине

Это пошаговая инструкция для человека, который никогда не запускал веб-сервисы. Делать всё по порядку, ничего не пропуская. Команды нужно копировать целиком и вставлять в окно командной строки (вставка — правая кнопка мыши или Ctrl+V), затем нажимать Enter.

Что получится в конце: на этой же Windows-машине в браузере откроется страница «Генератор ветвей дендрита с шипиками». На ней выбираются условия (вид, тип клетки, компартмент, длина ветви и так далее), нажимается «Сгенерировать», и появляется трёхмерная ветвь с шипиками, таблицы её характеристик и кнопки скачивания. Страница работает, пока открыто чёрное окно с сервером. Ничего не публикуется в интернет: по умолчанию страницу видит только эта машина.

Как устроено приложение, описано в `webapp-architecture.md`. Здесь только запуск.

**Короткий путь на 30.11.2026 (рекомендуется):** шаги 1–3 этого документа на Windows → сборка набора «мышь + человек» из актуальных моделей по **разделу 11** (не по 4.2: там набор от 17.11 только для мыши) → копирование папки набора на мак и запуск по **разделу 12**. Разделы 4.1–4.3 оставлены как справка о ключах сборки и истории наборов.

## 0. Словарь

- **Командная строка (Anaconda Prompt)** — чёрное окно, в которое вводятся команды.
- **Окружение `neuron-model`** — набор программ Python проекта. Оно уже установлено на этой машине; его нужно только «включить» командой `conda activate neuron-model`.
- **Набор моделей (bundle)** — одна папка, в которую один раз копируются обученные модели (ствол T0, число и положения шипиков P) и библиотека шипиков. Сервер читает только её. Собирается шагом 4, потом используется сколько угодно раз.
- **Сервер** — программа, которая держит страницу открытой. Запускается шагом 5 и работает, пока не закрыть окно или не нажать Ctrl+C.
- **Адрес `http://127.0.0.1:8000`** — адрес страницы на этой же машине. `127.0.0.1` означает «этот компьютер», `8000` — номер «двери» (порт), через которую сервер принимает запросы.

## 1. Открыть командную строку и перейти в папку проекта

1. Нажмите кнопку «Пуск», наберите `Anaconda Prompt` и откройте его. Если вместо Anaconda установлен Miniforge, откройте `Miniforge Prompt`. Подойдёт то окно, в котором вы обычно запускаете скрипты проекта и ночные цепочки `.bat`.
2. Перейдите в папку репозитория:

   ```
   cd /d C:\Users\Student\LipsEkaterina\GitHub\spinetool
   ```

   Ключ `/d` нужен, если окно открылось на другом диске.
3. Включите окружение проекта:

   ```
   conda activate neuron-model
   ```

   Слева в строке должно появиться `(neuron-model)`. Если там `(base)`, окружение не включилось: повторите команду и проверьте, нет ли опечатки.

Эти три действия нужно повторять каждый раз, когда открывается новое окно командной строки.

## 2. Получить свежий код

Код приложения правился на маке, поэтому сначала заберите изменения:

```
git pull
```

Нормальный ответ — список изменённых файлов или `Already up to date.`. Если git пишет, что ваши локальные изменения будут перезаписаны (`Your local changes ... would be overwritten`), ничего не удаляйте: выполните `git status`, перепишите список файлов и сначала разберитесь с ними (или спросите Claude).

Проверка, что код на месте: должны существовать файлы `scripts\neuron_model\run_webapp.py` и `docs\neuron-model\webapp\webapp-windows-deployment.md` (этот документ).

## 3. Установить две библиотеки для сервера (один раз)

Приложению нужны `fastapi` (сам веб-сервис) и `uvicorn` (программа, которая его запускает). В файле `requirements\pip_win_requirements.txt` они указаны без номеров версий. Установите их в окружение `neuron-model` (оно должно быть включено, см. шаг 1):

```
python -m pip install fastapi uvicorn
```

Установка занимает минуту и требует интернета. Вместе с ними установятся небольшие зависимости (`pydantic`, `starlette`, `anyio`, `h11`, `click`). На маке код проверен с версиями fastapi 0.162.5, uvicorn 0.54.0, pydantic 2.14.3. Если с самыми новыми версиями что-то пойдёт не так, поставьте ровно эти:

```
python -m pip install fastapi==0.162.5 uvicorn==0.54.0
```

Проверка:

```
python -c "import fastapi, uvicorn; print(fastapi.__version__, uvicorn.__version__)"
```

Должны напечататься два номера версии. Если вместо этого `ModuleNotFoundError`, библиотеки установились не в то окружение: проверьте, что слева написано `(neuron-model)`, и повторите установку.

Необязательная проверка кода (несколько секунд, ничего не меняет):

```
python -m pip install httpx
python -m pytest tests\neuron_model\test_webapp.py -q
```

Должно быть написано `16 passed` (без `skipped`: тест сервера на Windows уже не пропускается, если стоят fastapi и httpx).

## 4. Собрать набор моделей (один раз на каждую версию моделей)

Набор собирается сценарием `scripts\neuron_model\build_webapp_bundle.py`. Ему нужно указать, какие обученные модели брать. **Актуальные модели на 30.11 — в разделе 11.** Ниже — набор только для мыши по состоянию на 2026-11-17 (устарел: T0 и P обучены только на Minnie65) и описание ключей сборки.

### 4.1. Какие запуски брать

| Что | Папка | Почему эта |
| --- | --- | --- |
| Ствол, T0 | `runs\training\neuron-model\2026-11-17_025725_t0` | цепочка AA: изгиб подогнан по функционалам ветвей, κ rms и извилистость исправлены; обучен на возбуждающих и тормозных нейронах Minnie65 (`splits_v1`). Запасной вариант — `2026-11-15_044148_t0` (цепочка Y) |
| Число и положения шипиков, P | `runs\training\neuron-model\2026-11-15_045306_p1`, файл `p1b2_bundle.json` | цепочка Y: P1b2 (отталкивание шипиков) поверх P0 `2026-11-15_044243_p0` с подробными типами клеток (5P-NP, 23P, BPC, MC и другие) и своим разбросом эффекта нейрона у тормозных |
| Шипики, возбуждающие | `runs\training\neuron-model\2026-11-03_015237_mogen-conditional-v3\meshes_poisson_d8_pw8\cond_cell_type_binary-excitatory_g1.25_seed_1_n500` | условный MoGen v3, 500 шипиков, сетки пересобраны выбранной цепочкой Пуассона d8_pw8 (тот же пул, что в сборках Z5) |
| Шипики, тормозные | `...\meshes_poisson_d8_pw8\cond_cell_type_binary-inhibitory_g1.25_seed_1_n500` | то же для тормозных |
| Шипики подробных типов (по желанию) | `...\meshes_poisson_d8_pw8\cond_cell_type-4P_g1.5_seed_1`, `...-6P-CT_g1.5_seed_1`, `...-BPC_g1.5_seed_1`, `...-MC_g1.5_seed_1` | созданы в цепочке Y. Различие подробных типов у генератора слабое (Z3), поэтому эти библиотеки необязательны: без них подробный тип всё равно влияет на число шипиков через P0 |
| Реальные шипики для подбора по радиусу ствола | `C:\Users\Student\LipsEkaterina\data\minnie65\preprocessed_branches\branch_spines.parquet` | предобработка ветвей Minnie65 |
| Реальные ветви для вкладки «Сравнение с данными» | `C:\Users\Student\LipsEkaterina\data\minnie65\preprocessed_branches\branches.parquet` | то же |

**Перед сборкой проверьте, что папки существуют.** Откройте их в Проводнике или выполните (каждая строка должна напечатать `да`):

```
if exist runs\training\neuron-model\2026-11-17_025725_t0\report.json (echo да) else (echo НЕТ T0)
if exist runs\training\neuron-model\2026-11-15_045306_p1\p1b2_bundle.json (echo да) else (echo НЕТ P1)
if exist runs\training\neuron-model\2026-11-03_015237_mogen-conditional-v3\meshes_poisson_d8_pw8\cond_cell_type_binary-excitatory_g1.25_seed_1_n500 (echo да) else (echo НЕТ шипиков exc)
if exist runs\training\neuron-model\2026-11-03_015237_mogen-conditional-v3\meshes_poisson_d8_pw8\cond_cell_type_binary-inhibitory_g1.25_seed_1_n500 (echo да) else (echo НЕТ шипиков inh)
if exist C:\Users\Student\LipsEkaterina\data\minnie65\preprocessed_branches\branch_spines.parquet (echo да) else (echo НЕТ branch_spines)
```

Если какой-то папки нет, не выдумывайте замену: посмотрите в Проводнике, как она называется на самом деле (например, папки шипиков лежат внутри `meshes_poisson_d8_pw8`), и подставьте точное имя.

### 4.2. Команда сборки (только мышь, Minnie65)

Скопируйте целиком, все строки сразу (знак `^` в конце строки означает «команда продолжается на следующей строке»):

```
set V3=runs\training\neuron-model\2026-11-03_015237_mogen-conditional-v3\meshes_poisson_d8_pw8
set B=C:\Users\Student\LipsEkaterina\data\minnie65\preprocessed_branches
python scripts\neuron_model\build_webapp_bundle.py ^
  --t0-run runs\training\neuron-model\2026-11-17_025725_t0 ^
  --p0-run runs\training\neuron-model\2026-11-15_045306_p1 --p0-bundle p1b2_bundle.json ^
  --spines any=%V3%\cond_cell_type_binary-excitatory_g1.25_seed_1_n500 ^
  --spines mouse/excitatory=%V3%\cond_cell_type_binary-excitatory_g1.25_seed_1_n500 ^
  --spines mouse/inhibitory=%V3%\cond_cell_type_binary-inhibitory_g1.25_seed_1_n500 ^
  --context-spines %B%\branch_spines.parquet ^
  --branches-reference %B%\branches.parquet ^
  --max-spines-per-key 500 --bundle-id minnie65_2026-11-17
```

Чтобы добавить библиотеки подробных типов, перед строкой `--context-spines` вставьте строки вида (тип должен соответствовать двоичному: 4P и 6P-CT — `excitatory`, BPC и MC — `inhibitory`; иначе сборка остановится с ошибкой):

```
  --spines mouse/excitatory/4P=%V3%\cond_cell_type-4P_g1.5_seed_1 ^
  --spines mouse/excitatory/6P-CT=%V3%\cond_cell_type-6P-CT_g1.5_seed_1 ^
  --spines mouse/inhibitory/BPC=%V3%\cond_cell_type-BPC_g1.5_seed_1 ^
  --spines mouse/inhibitory/MC=%V3%\cond_cell_type-MC_g1.5_seed_1 ^
```

Что происходит во время сборки: для каждой библиотеки шипиков считаются морфометрики каждого шипика (около 0,5 с на шипик), строки `[webapp-bundle] ...: 50 / 500 meshes` показывают ход работы. На три ключа по 500 шипиков уйдёт примерно 10–15 минут, с подробными типами дольше. Компьютер в это время можно не трогать.

Последняя строка при успехе:

```
[webapp-bundle] done: python scripts/neuron_model/run_webapp.py --bundle C:\Users\Student\LipsEkaterina\GitHub\spinetool\models\webapp\minnie65_2026-11-17
```

Готовый набор лежит в `models\webapp\minnie65_2026-11-17\` (папка не попадает в git). Запишите её в `runs-and-outputs-registry.md`.

Полезные ключи сценария (все ключи — `python scripts\neuron_model\build_webapp_bundle.py --help`):

- `--bundle-id <имя>` — имя папки набора. Если папка с таким именем уже есть и не пуста, сборка откажется: выберите другое имя.
- `--t0-model parabola_mix` — какой вариант профиля радиуса T0 брать, если не тот, что выбран в `report.json`.
- `--max-spines-per-key 500` — не больше стольких шипиков на ключ библиотеки (0 = все).
- `--no-morphometrics` — не считать морфометрики шипиков (быстро, но в таблице шипиков на странице не будет длины, объёма и т. п.). Нужен, если морфометрики падают с ошибкой CGAL.
- `--max-length-um 100` и `--max-spines 400` — пределы длины ветви и числа шипиков на ветвь для пользователей страницы.
- `--all-categories` — показывать на странице и те сочетания условий, на которых T0 не обучался (с предупреждением). Обычно не нужен.

### 4.3. Набор для мыши и человека (после цепочки AB)

Цепочка `overnight\2026-11-18_AB_mogen-compare-h01.bat` обучает T0, P0 и P1 сразу на Minnie65 и H01 (вид — условие модели). Когда она выполнится, имена новых папок будут в её журнале `logs_AB.txt` и в реестре. В команде ниже **угловые скобки — заглушки**, их нужно заменить настоящими именами:

```
set V3=runs\training\neuron-model\2026-11-03_015237_mogen-conditional-v3\meshes_poisson_d8_pw8
set B=C:\Users\Student\LipsEkaterina\data\minnie65\preprocessed_branches
set H=C:\Users\Student\LipsEkaterina\data\h01\preprocessed_branches
python scripts\neuron_model\build_webapp_bundle.py ^
  --t0-run runs\training\neuron-model\<папка T0 цепочки AB>_t0 ^
  --p0-run runs\training\neuron-model\<папка P1 цепочки AB>_p1 ^
  --spines any=%V3%\cond_cell_type_binary-excitatory_g1.25_seed_1_n500 ^
  --spines mouse/excitatory=%V3%\cond_cell_type_binary-excitatory_g1.25_seed_1_n500 ^
  --spines mouse/inhibitory=%V3%\cond_cell_type_binary-inhibitory_g1.25_seed_1_n500 ^
  --context-spines %B%\branch_spines.parquet %H%\branch_spines.parquet ^
  --branches-reference %B%\branches.parquet %H%\branches.parquet ^
  --max-spines-per-key 500 --bundle-id minnie65_h01_<дата>
```

Здесь `--p0-bundle` не указан: берётся `p0_bundle.json` запуска P1, то есть модель, выбранная `fit_p1.py` (обычно P1b2). Чтобы взять P1b2 явно, добавьте `--p0-bundle p1b2_bundle.json`.

Важно: **для человека пока нет своей библиотеки сгенерированных шипиков.** MoGen v4 (с условием вида) обучается в той же цепочке AB, но сетки шипиков человека из него ещё не сгенерированы. Без библиотеки `human/...` страница для человека возьмёт шипики из ключа `any` (шипики мыши) и предупредит об этом. Когда v4 будет готов, сгенерируйте шипики человека (имя папки v4 — из журнала AB; проверьте сетки, прежде чем включать их в набор):

```
python scripts\neuron_model\generate_mogen.py --run runs\training\neuron-model\<папка>_mogen-conditional-v4-h01 ^
  --condition species=human,cell_type_binary=excitatory --guidance 1.25 --n-samples 500 --seed 1
```

Сценарий напечатает папку с сетками. Её добавляют в сборку строкой `--spines human/excitatory=<эта папка> ^` (и так же для `cell_type_binary=inhibitory` → `human/inhibitory`).

Подробные типы человека (PYRAMIDAL, SPINY_ATYPICAL, INTERNEURON) появятся в списке на странице, если у P0 цепочки AB есть для них столбцы (не меньше трёх обучающих нейронов на тип) или если для них есть своя библиотека (`--spines human/excitatory/PYRAMIDAL=...`).

## 5. Запустить сервер

В окне с включённым `(neuron-model)` в папке репозитория:

```
python scripts\neuron_model\run_webapp.py --bundle models\webapp\minnie65_2026-11-17 --port 8000
```

(вместо `minnie65_2026-11-17` — имя вашего набора из шага 4).

Через несколько секунд в окне появится примерно такое:

```
[webapp] bundle models\webapp\minnie65_2026-11-17 -> http://127.0.0.1:8000/
INFO:     Started server process [12345]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Это значит, что сервер работает. **Не закрывайте это окно** — пока оно открыто, страница доступна. Строки `INFO: 127.0.0.1:... "GET /api/options HTTP/1.1" 200 OK`, которые будут появляться дальше, — это нормальный журнал запросов страницы.

Ключи `run_webapp.py` (все — `python scripts\neuron_model\run_webapp.py --help`):

- `--bundle <папка>` — набор моделей (обязательно);
- `--port 8000` — номер порта; если 8000 занят, возьмите 8001, 8080 и т. п.;
- `--host 127.0.0.1` — кто может открыть страницу (по умолчанию только эта машина, см. раздел 9);
- `--cache-size 64` — сколько последних результатов держать в памяти;
- `--cache-dir <папка>` — записывать параметры результатов на диск, чтобы скачивание старого результата работало и после того, как он вытеснен из памяти;
- `--max-concurrent 2` — сколько генераций выполнять одновременно.

## 6. Открыть страницу

Откройте браузер (Chrome, Edge или Firefox) на этой же машине и введите в адресной строке:

```
http://127.0.0.1:8000
```

**Странице нужен интернет**: библиотеки трёхмерной графики (Three.js) и графиков (Plotly) она загружает из сети. Без интернета форма будет работать, а трёхмерная ветвь и графики не появятся.

Что вы должны увидеть:

1. Сверху — заголовок «Генератор ветвей дендрита с шипиками», справа — имя набора моделей, папки T0 и P и список библиотек шипиков с числом шипиков.
2. Слева — форма «Условия»: вид, тип клетки, компартмент, подробный тип клетки, длина ветви, расстояние от сомы, «концевая ветвь», зерно генератора. Списки зависят друг от друга: при смене вида меняется список подробных типов (у мыши — 23P, 4P, 5P-IT, BPC, MC и т. д., у человека — PYRAMIDAL, SPINY_ATYPICAL, INTERNEURON), при смене типа клетки на «тормозная» компартмент становится «дендрит тормозного нейрона». Если в наборе только мышь, в списке «Вид» будет одно значение.
3. Справа — текст «Как пользоваться».

Нажмите «Сгенерировать». Через одну-несколько секунд появятся плитки с числами (длина, радиус, число шипиков, плотность, библиотека шипиков), трёхмерная ветвь (вращение — левая кнопка мыши, масштаб — колесо, сдвиг — правая кнопка) и вкладки «Ствол», «Расстановка шипиков», «Шипики», «Сравнение с данными», «Скачать». Щелчок по строке таблицы шипиков выделяет шипик на ветви и показывает его отдельно справа.

Жёлтые плашки над результатом — предупреждения, а не ошибки: например, что для выбранного подробного типа нет своей библиотеки шипиков и шипики взяты из общей. Красные плашки под формой — ошибки запроса (например, длина вне допустимого диапазона); исправьте поле и нажмите «Сгенерировать» снова.

Одинаковые условия и зерно всегда дают одну и ту же ветвь. Адрес страницы после генерации содержит параметры запроса (`#q=...`): по такой ссылке на этой же машине откроется та же ветвь.

## 7. Остановить сервер

Перейдите в чёрное окно с сервером и нажмите **Ctrl+C** (один раз, подождите пару секунд). Появится `Shutting down` / `Finished server process`, и снова станет можно вводить команды. После этого страница в браузере перестанет отвечать — это нормально. Можно также просто закрыть окно.

## 8. Запустить снова в другой день

Шаги 2–4 повторять не нужно (если код и модели не менялись). Достаточно:

```
cd /d C:\Users\Student\LipsEkaterina\GitHub\spinetool
conda activate neuron-model
python scripts\neuron_model\run_webapp.py --bundle models\webapp\minnie65_2026-11-17 --port 8000
```

и открыть `http://127.0.0.1:8000`. Если код обновлялся (`git pull`), а модели нет, тот же набор продолжает работать. Если появились новые модели, соберите новый набор шагом 4 с другим `--bundle-id`, старый оставьте (ветви воспроизводятся только с тем набором, с которым они получены).

## 9. Как открыть страницу с другого компьютера той же сети (по желанию)

По умолчанию сервер принимает запросы только с этой машины (`127.0.0.1`). Чтобы коллега в той же локальной сети открыл страницу со своего компьютера:

1. Узнайте адрес этой машины в сети: в командной строке выполните `ipconfig` и найдите строку `IPv4-адрес` (`IPv4 Address`) у активного подключения (Ethernet), например `192.168.1.57`.
2. Запустите сервер так, чтобы он принимал запросы из сети:

   ```
   python scripts\neuron_model\run_webapp.py --bundle models\webapp\minnie65_2026-11-17 --host 0.0.0.0 --port 8000
   ```
3. Windows может показать окно брандмауэра «Разрешить доступ python.exe?». Разрешайте **только для частных сетей** (Private), не для общественных. Без разрешения коллега не сможет подключиться.
4. Коллега открывает в браузере `http://192.168.1.57:8000` (ваш адрес из пункта 1).

**Осторожно.** У страницы нет пароля и шифрования: в режиме `--host 0.0.0.0` её может открыть любой, кто находится в той же сети и знает адрес, и запустить на этой машине генерацию (она занимает процессор). Данные проекта через страницу не выдаются, только сгенерированные ветви и модели в составе набора. Включайте этот режим только на время показа и останавливайте сервер (Ctrl+C) после. Для доступа из интернета так делать нельзя: нужен отдельный сервер с HTTPS и ограничением частоты запросов (см. `webapp-architecture.md`, раздел «Ограничения и развёртывание»).

## 10. Частые ошибки и что они значат

| Что видно | Что это значит | Что делать |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'fastapi'` или `uvicorn is not installed: python -m pip install fastapi uvicorn` | библиотеки сервера не установлены в включённое окружение | проверьте `(neuron-model)` слева, выполните шаг 3 |
| `ModuleNotFoundError: No module named 'torch'` / `'trimesh'` / `'manifold3d'` | включено не то окружение (например, `base`) | `conda activate neuron-model`; если `manifold3d` всё равно нет — `python -m pip install -r requirements\pip_win_requirements.txt` |
| `'conda' is not recognized as an internal or external command` | открыта обычная командная строка, а не Anaconda Prompt | откройте Anaconda Prompt / Miniforge Prompt (шаг 1) |
| `[Errno 10048] error while attempting to bind on address ('127.0.0.1', 8000)` или «only one usage of each socket address» | порт 8000 уже занят (часто — уже запущенным сервером в другом окне) | закройте другое окно с сервером или запустите с `--port 8001` и откройте `http://127.0.0.1:8001` |
| Браузер пишет «Не удается получить доступ к сайту» / `ERR_CONNECTION_REFUSED` | сервер не запущен, остановлен или запущен на другом порту | проверьте, что окно сервера открыто и в нём есть `Uvicorn running on ...`; сверьте номер порта |
| `OSError: [WinError 127] ... torch\lib\shm.dll` | на Windows torch не загружается, если его импортировали после pandas / scipy | сценарии `run_webapp.py` и `build_webapp_bundle.py` уже импортируют torch первым; ошибка возможна, только если вы пишете свой код на Python — тогда первой строкой ставьте `import torch` |
| `OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized` | конфликт двух копий OpenMP | сценарии сами ставят `KMP_DUPLICATE_LIB_OK=TRUE`; в своём коде перед запуском выполните `set KMP_DUPLICATE_LIB_OK=TRUE` |
| Окно брандмауэра Windows при запуске | сервер просит разрешения принимать соединения | при `--host 127.0.0.1` можно нажать «Отмена» — страница на этой машине всё равно работает; при `--host 0.0.0.0` см. раздел 9 |
| `FileExistsError: ... exists and is not empty: choose another --bundle-id` | набор с таким именем уже собран | возьмите другое `--bundle-id` или используйте готовый набор |
| `FileNotFoundError: ... report.json` / `t0_....json` или `no p1b2_bundle.json in ...` | неверная папка запуска T0 или P | сверьте имя папки в Проводнике (шаг 4.1) |
| `ValueError: no spine meshes under ...` | в указанной папке шипиков нет сеток | проверьте путь; папка шипиков должна содержать подпапки с `generated_mesh_postprocessed.off` |
| `ValueError: spine library key 'mouse/excitatory/BPC': BPC is a mouse / inhibitory type` | подробный тип записан не под тем двоичным типом или видом | исправьте ключ (`mouse/inhibitory/BPC`) |
| `KeyError: 'chosen'` при сборке | в `report.json` запуска T0 нет выбранного варианта | добавьте `--t0-model parabola_mix` |
| ошибка CGAL / `RuntimeError` при подсчёте морфометрик | не работает сборка CGAL | соберите набор с `--no-morphometrics` и сообщите об ошибке |
| На странице нет трёхмерной ветви и графиков, форма есть | нет интернета, библиотеки графики не загрузились | подключите интернет и обновите страницу (F5) |
| Красная плашка «ствол не прошёл геометрические проверки ни в одной из ... попыток» | модель не смогла построить ствол с такими условиями | смените зерно (кнопка ⟳) или длину |
| Красная плашка «сервер занят другими генерациями» | одновременно идёт больше `--max-concurrent` генераций | подождите и повторите |

Если ошибка не из таблицы, скопируйте последние 30 строк из окна сервера (выделить мышью, Enter) и покажите их Claude.

## 11. Набор «мышь + человек» из актуальных моделей (сверено с реестром 30.11)

Это рекомендуемый набор для показа (в том числе для защиты проекта). Модели:

| Что | Папка | Почему эта |
| --- | --- | --- |
| Ствол, T0 | `runs\training\neuron-model\2026-11-20_004810_t0` | цепочка AH: Minnie65 + H01, подгонка по квантилям функционалов, масштаб памяти изгиба зависит от радиуса (γ 0,73); функционалы в пределах шумового уровня (W₁/σ 0,098 при 0,096), в CV по нейронам каждый значим не более чем в 1 блоке из 5. Именно эта модель описана в итоговом отчёте |
| Число и положения шипиков, P | `runs\training\neuron-model\2026-11-17_072620_p1`, файл `p1b2_bundle.json` | последний P на Minnie65 + H01: P1b2 (два кольца отталкивания) поверх P0 `2026-11-17_071639_p0` (ZINB, подробные типы клеток) |
| Шипики мыши | условный MoGen v3, `cond_cell_type_binary-{excitatory,inhibitory}_g1.25_seed_1_n500`, цепочка Пуассона d8_pw8 | лучшая условная модель шипиков мыши (тот же пул, что в сборках Z5) |
| Шипики человека | MoGen v4, `v4_human_{excitatory,inhibitory}_g1.25_seed_1` (цепочка AG) | единственная модель с условием вида |

Почему не новее. T0 с эффектом нейрона (`2026-11-25_015330_t0-neuron`, цепочка AN) приложение прочитать может, но его преимущество в том, что ветви ОДНОГО нейрона похожи по толщине. Страница порождает по одной ветви на запрос, эффект нейрона тогда разыгрывается заново для каждой ветви, и модель ведёт себя как T0 цепочки AH (радиус +13 нм на втором зерне против +12 нм у AH). Безусловная MoGen A реалистичнее v3, но не знает тип клетки, поэтому для страницы с выбором типа берётся v3. Штраф на размер шипиков (цепочка AQ) ещё обучается: если он исправит размер, набор нужно будет пересобрать с новыми шипиками под новым `--bundle-id`.

Проверьте папки (каждая строка — `да`):

```
set V3=runs\training\neuron-model\2026-11-03_015237_mogen-conditional-v3\meshes_poisson_d8_pw8
set V4=runs\training\neuron-model\2026-11-17_085545_mogen-conditional-v4-h01\meshes_poisson_d8_pw8
if exist runs\training\neuron-model\2026-11-20_004810_t0\report.json (echo да) else (echo НЕТ T0)
if exist runs\training\neuron-model\2026-11-17_072620_p1\p1b2_bundle.json (echo да) else (echo НЕТ P1)
if exist %V3%\cond_cell_type_binary-excitatory_g1.25_seed_1_n500 (echo да) else (echo НЕТ v3 exc)
if exist %V3%\cond_cell_type_binary-inhibitory_g1.25_seed_1_n500 (echo да) else (echo НЕТ v3 inh)
if exist %V4%\v4_human_excitatory_g1.25_seed_1 (echo да) else (echo НЕТ v4 human exc)
if exist %V4%\v4_human_inhibitory_g1.25_seed_1 (echo да) else (echo НЕТ v4 human inh)
```

Сборка (около 20–30 минут: морфометрики примерно 2000 шипиков):

```
set V3=runs\training\neuron-model\2026-11-03_015237_mogen-conditional-v3\meshes_poisson_d8_pw8
set V4=runs\training\neuron-model\2026-11-17_085545_mogen-conditional-v4-h01\meshes_poisson_d8_pw8
set B=C:\Users\Student\LipsEkaterina\data\minnie65\preprocessed_branches
set H=C:\Users\Student\LipsEkaterina\data\h01\preprocessed_branches
python scripts\neuron_model\build_webapp_bundle.py ^
  --t0-run runs\training\neuron-model\2026-11-20_004810_t0 ^
  --p0-run runs\training\neuron-model\2026-11-17_072620_p1 --p0-bundle p1b2_bundle.json ^
  --spines any=%V3%\cond_cell_type_binary-excitatory_g1.25_seed_1_n500 ^
  --spines mouse/excitatory=%V3%\cond_cell_type_binary-excitatory_g1.25_seed_1_n500 ^
  --spines mouse/inhibitory=%V3%\cond_cell_type_binary-inhibitory_g1.25_seed_1_n500 ^
  --spines human/excitatory=%V4%\v4_human_excitatory_g1.25_seed_1 ^
  --spines human/inhibitory=%V4%\v4_human_inhibitory_g1.25_seed_1 ^
  --context-spines %B%\branch_spines.parquet %H%\branch_spines.parquet ^
  --branches-reference %B%\branches.parquet %H%\branches.parquet ^
  --max-spines-per-key 500 --bundle-id minnie65_h01_2026-11-30
```

Затем проверьте его на Windows (раздел 5, `--bundle models\webapp\minnie65_h01_2026-11-30`) и запишите в реестр. Если папка `minnie65_h01_2026-11-24` уже собрана по прежней редакции этого раздела, она состоит из тех же моделей: пересобирать не нужно, используйте её и подставляйте её имя в разделе 12.

Шипики v3 крупнее реальных по объёму на 40 % по медиане, v4 ещё больше (у мыши до +74 %). Длина при этом верная. Для показа это допустимо, но об этом стоит сказать.

## 12. Запуск на маке

Запустить сервер на маке можно: код приложения не зависит от системы, а все нужные библиотеки, кроме `fastapi` и `uvicorn`, в маковском окружении `neuron-model` уже есть (`numpy`, `scipy`, `pandas`, `trimesh`, `manifold3d`, `torch` из conda-forge). Генерация идёт на процессоре, видеокарта не нужна: шипики берутся из библиотеки набора, а не генерируются на лету. Сервер читает только папку набора, папки `runs\` и данные проекта на маке не нужны.

Собирать набор на маке не нужно и не стоит: для этого понадобились бы копии запусков T0, P1 и сотен мегабайт сеток шипиков, а подсчёт морфометрик 2000 шипиков — тяжёлая работа, которая по правилам проекта делается на Windows. Поэтому порядок такой: собрать набор на Windows (раздел 4 или 11) → скопировать одну папку на мак → установить две библиотеки → запустить.

### 12.1. Скопировать набор с Windows на мак

1. На Windows узнайте размер папки набора (обычно сотни мегабайт):

   ```
   dir /s models\webapp\minnie65_h01_2026-11-30 | find "File(s)"
   ```
2. Скопируйте папку `models\webapp\minnie65_h01_2026-11-30` целиком на NAS (например, в `O:\neuron-model\webapp\`), на флешку или в облако.
3. На маке положите её в репозиторий так, чтобы получилось
   `~/Documents/GitHub/spinetool/models/webapp/minnie65_h01_2026-11-30/manifest.json`.
   Папка `models/webapp/` исключена из git, коммитить её не нужно. Пути внутри набора относительные, переносить его можно куда угодно.

Проверка в Терминале (должны напечататься `manifest.json`, `t0_model.json`, `limits.json`, `p0_bundle.json` и папка `spine_library`):

```
ls ~/Documents/GitHub/spinetool/models/webapp/minnie65_h01_2026-11-30
```

### 12.2. Подготовить окружение (один раз)

Откройте **Терминал** (Spotlight: Cmd+Пробел, наберите «Терминал»). Затем:

```
cd ~/Documents/GitHub/spinetool
git pull
conda activate neuron-model
python -m pip install fastapi==0.162.5 uvicorn==0.54.0
```

`fastapi` и `uvicorn` — чистые Python-библиотеки без собственных бинарных частей, поэтому, в отличие от `pymeshlab` или `open3d`, конфликта OpenMP (`OMP: Error #15`) они не вызывают. Именно с этими версиями код приложения проверялся. Проверка:

```
python -c "import fastapi, uvicorn, manifold3d, trimesh; print('ok', fastapi.__version__, uvicorn.__version__)"
```

Необязательная проверка кода (около 10 секунд, `httpx` нужен только тесту сервера):

```
python -m pip install httpx
python -m pytest tests/neuron_model/test_webapp.py -q
```

Должно быть `16 passed` без `skipped`.

Если `conda activate` пишет `CondaError: Run 'conda init' before 'conda activate'` или `zsh: command not found: conda`, выполните один раз `conda init zsh` (если conda не находится совсем — `~/miniforge3/bin/conda init zsh` или путь к вашей установке), закройте и снова откройте Терминал.

### 12.3. Запустить и открыть

```
cd ~/Documents/GitHub/spinetool
conda activate neuron-model
python scripts/neuron_model/run_webapp.py --bundle models/webapp/minnie65_h01_2026-11-30 --port 8000
```

Когда появится строка `Uvicorn running on http://127.0.0.1:8000`, откройте в Safari или Chrome адрес `http://127.0.0.1:8000`. Остановка — Ctrl+C в окне Терминала. Всё, что написано в разделах 6–8 о странице, относится и к маку; пути пишутся через `/`, а не через `\`.

### 12.4. Особенности мака

| Что видно | Что делать |
| --- | --- |
| окно «Разрешить приложению python принимать входящие сетевые подключения?» | при `--host 127.0.0.1` можно отказать: страница на этом маке работает и так |
| `address already in use` | порт занят (часто уже запущенным сервером в другой вкладке Терминала): закройте её или возьмите `--port 8001` |
| `ModuleNotFoundError: No module named 'manifold3d'` | `python -m pip install -r requirements/pip_macos_requirements.txt` |
| `OMP: Error #15` при запуске | в окружение попала pip-библиотека со своим OpenMP; выполните `python -m pip list | grep -i -E "pymeshlab|open3d"` и покажите результат Claude, окружение не переустанавливайте |
| нет трёхмерной ветви и графиков | нет интернета: Three.js и Plotly страница загружает из сети. На защите проверьте интернет заранее или попросите Claude положить эти библиотеки в `static/` для работы без сети |
| первая генерация дольше остальных | при первом запросе с новым ключом загружается библиотека шипиков этого ключа; следующие запросы идут быстрее |
