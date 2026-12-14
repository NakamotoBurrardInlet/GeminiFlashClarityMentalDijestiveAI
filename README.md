# Clarity & Digestion Telemetry Loop (`clarity_digestion_loop_v7.py`) — Multilingual Documentation

> **Note on "God's Language":** Because there is no single universally agreed-upon literal "God's language," the final section renders the documentation in **Classical / Ancient Hebrew** (*Lashon HaKodesh* — traditionally revered as the sacred language of creation) alongside a formal mathematical/computational cipher representation.

---

## Table of Contents

1. [English — WHAT, WHY, HOW & Python 3 History](#english)
2. [Russian — Русский — ЧТО, ЗАЧЕМ, КАК и история Python 3](#russian)
3. [Spanish — Español — QUÉ, POR QUÉ, CÓMO e historia de Python 3](#spanish)
4. [Portuguese — Português — O QUÊ, POR QUÊ, COMO e história do Python 3](#portuguese)
5. [Mandarin Chinese — 简体中文 — 是什么、为什么、怎么做 以及 Python 3 历史](#mandarin)
6. [God's Language — Classical Hebrew / לשון הקודש & Symbolic Notation](#gods-language)

---

<a id="english"></a>
## 1. English

### WHAT Is This Project?
`clarity_digestion_loop_v7.py` is a continuous, asynchronous Python 3 telemetry and behavioral-routine loop powered by **`gemini-2.5-flash`**. It combines multi-channel signal processing, orbital pass calculations, a 4-stage adaptive transistor state sequencer, AI-assisted wellness coaching, and multi-format persistence:
* **EEG Signal Feature Extraction (`mne` + `scipy`):**
  * Generates or ingests multi-channel EEG time-series recordings (`Fp1`, `Fp2`, `C3`, `C4`, `Oz`) sampled at `250.0 Hz`.
  * Applies a `1.0–45.0 Hz` bandpass filter and computes Welch power spectral density (PSD) across Theta (`4–7 Hz`), Alpha (`8–12 Hz`), Beta (`13–30 Hz`), and Gamma (`31–45 Hz`) bands.
  * Calculates the Alpha/Beta ratio and identifies the dominant frequency band per channel.
* **Sky & Orbital Tracking (`skyfield`):**
  * Loads CelesTrak station orbital elements (`stations.tle`) and computes topocentric altitude (`deg`), azimuth (`deg` normalized to `[0, 360)`), slant range (`km`), radial range rate (`km/s`), horizon visibility (`UP`/`DOWN`), and constellation code (`RA`/`Dec`) relative to a ground observer (defaulting to Vancouver, BC: `49.2827° N, -123.1207° W`, `50.0 m`).
* **AI Clarity & Digestion Engine (`google-genai` + `gemini-2.5-flash`):**
  * Resolves API credentials from `.env` or environment variables (`GEMINI_API_KEY`, `GOOGLE_API_KEY`).
  * Evaluates each telemetry frame using `gemini-2.5-flash` with `ThinkingConfig` (`LOW`, `MEDIUM`, `HIGH`, `XHIGH`) to score **`mental_clarity_score`** (`0.0–1.0`) and **`digestion_support_score`** (`0.0–1.0`), emitting practical daily-routine guidance.
  * Automatically enters an exponential cooldown and falls back to local spectral-orbital evaluation if API permissions (`403`/`404`) or network connectivity are interrupted.
* **Adaptable Transistor Behavior Sequencer (`TransistorBehaviorSequencer`):**
  * Steps a 4-stage transistor array (`T0`–`T3`) with binary gate states (`0`/`1`), bias voltage (`V`), and drive current (`mA`) driven by EEG Alpha/Beta dynamics, satellite horizon visibility, and AI clarity/digestion hints:
    * `T0`: *Calm Posture & Unhurried Meals* $\rightarrow$ `wifi-ground-antenna`
    * `T1`: *Focused Clarity & Steady Hydration* $\rightarrow$ `sky-mne-telemetry`
    * `T2`: *Parasympathetic Digestion & Slow Breathing* $\rightarrow$ `wifi-ground-antenna`
    * `T3`: *Evening Reset & Restorative Routine* $\rightarrow$ `sky-mne-telemetry`
* **Multi-Format Telemetry Persistence:**
  * Streams human-readable logs to the terminal and `telemetry.log`.
  * Appends serialized JSON frames (`PipelineFrame`) to `telemetry.mccos`.
  * Writes structured summary records to SQLite (`telemetry.db`, table `clarity_digestion_frames`) in WAL mode.

### WHY Was It Built This Way?
* **Resilient Continuous Execution:** Cloud API keys can face permission restrictions (`403`), model availability issues (`404`), or offline periods. Using `.env` priority loading (`override_existing=True`), exponential retry backoff, and deterministic local fallback ensures the main loop never crashes.
* **Structured State Modeling:** Combining `pydantic` data validation with a discrete 4-stage transistor state vector (`T0`–`T3`) keeps telemetry outputs, routing targets (`sky-mne-telemetry` vs. `wifi-ground-antenna`), and daily clarity/digestion pacing transparent and reproducible.
* **Non-Blocking I/O & Clean Shutdowns:** Offloading synchronous Gemini API calls and SQLite/JSONL writes via `asyncio.to_thread` prevents loop stalls, while `SIGINT`/`SIGTERM` handlers close database connections cleanly.

### HOW to Set Up and Run It
1. **Place files together:** Save `clarity_digestion_loop_v7.py` and `.env` in the same folder.
2. **Install dependencies:**
   ```bash
   pip install mne numpy scipy skyfield pydantic google-genai
   ```
3. **Configure `.env`:**
   ```env
   GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
   GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"
   GEMINI_MODEL="gemini-2.5-flash"
   THINKING_LEVEL="MEDIUM"
   TELEMETRY_INTERVAL_SEC="1.0"
   OBSERVER_LAT_DEG="49.2827"
   OBSERVER_LON_DEG="-123.1207"
   OBSERVER_ELEVATION_M="50.0"
   SAT_LIMIT="5"
   ```
4. **Run the continuous loop:**
   ```bash
   python clarity_digestion_loop_v7.py
   ```
5. **Inspect outputs:** Monitor live terminal logs or inspect `telemetry.log`, `telemetry.mccos`, and `telemetry.db`. Press `Ctrl+C` for a graceful shutdown.

### Quick Overview of Python 3 & Its History
Python was created by **Guido van Rossum** and first released in **1991** (Python 0.9.0), emphasizing clean syntax, significant indentation, and a comprehensive standard library ("batteries included"). **Python 3.0** was released on **December 3, 2008** to resolve foundational design issues in Python 2—making `str` natively **Unicode**, turning `print` into a built-in function, separating true floating-point division (`/`) from floor division (`//`), and returning memory-efficient iterators and views across built-ins. Subsequent releases—especially **Python 3.5–3.7** (`async`/`await`, type annotations, f-strings, `dataclasses`) and **Python 3.8–3.13+** (walrus operator `:=`, structural pattern matching, specialized adaptive interpreter speedups, and enhanced typing)—established Python 3 as the cornerstone language for scientific signal processing, astronomy, data pipelines, and AI.

---

<a id="russian"></a>
## 2. Russian — Русский

### ЧТО это за проект? (WHAT)
`clarity_digestion_loop_v7.py` — это непрерывный асинхронный цикл телеметрии и поведенческой настройки на Python 3 на базе модели **`gemini-2.5-flash`**, объединяющий спектральный анализ ЭЭГ, орбитальное слежение, 4-каскадный транзисторный секвенсор состояний и многоформатное сохранение данных:
* **Обработка сигналов ЭЭГ (`mne` + `scipy`):** формирует или обрабатывает многоканальные сигналы (`Fp1`, `Fp2`, `C3`, `C4`, `Oz`) с частотой дискретизации `250.0 Гц`, выполняет полосовую фильтрацию (`1.0–45.0 Гц`), вычисляет спектральную плотность мощности (PSD) методом Уэлча в диапазонах тета (`4–7 Гц`), альфа (`8–12 Гц`), бета (`13–30 Гц`) и гамма (`31–45 Гц`), а также определяет альфа/бета-соотношение и доминирующий ритм.
* **Орбитальный мониторинг (`skyfield`):** загружает элементы орбит станций из CelesTrak (`stations.tle`) и вычисляет угол места, азимут (`[0, 360)`), дальность (`км`), радиальную скорость (`км/с`), видимость над горизонтом (`UP`/`DOWN`) и созвездие для наземного наблюдателя (по умолчанию Ванкувер, Канада: `49.2827° N, -123.1207° W`, `50.0 м`).
* **Модуль ясного ума и комфортного пищеварения (`google-genai` + `gemini-2.5-flash`):** оценивает каждый кадр телеметрии, рассчитывает показатели **`mental_clarity_score`** и **`digestion_support_score`** (`0.0–1.0`) и формирует практические рекомендации для повседневного режима, автоматически переходя на локальный расчёт при ошибках API (`403`/`404`) или отсутствии сети.
* **Адаптивный транзисторный секвенсор (`TransistorBehaviorSequencer`):** управляет 4 каскадами (`T0`–`T3`) с двоичными состояниями затвора (`0`/`1`), напряжением смещения (`V`) и током (`mA`), распределяя этапы фокусировки и спокойного пищеварения между каналами `wifi-ground-antenna` и `sky-mne-telemetry`.
* **Многоформатное хранение:** записывает логи в терминал и `telemetry.log`, кадры JSON в `telemetry.mccos` и сводные записи в SQLite (`telemetry.db`, таблица `clarity_digestion_frames` в режиме WAL).

### ЗАЧЕМ он устроен именно так? (WHY)
* **Непрерывная работа без сбоев:** приоритетная загрузка `.env`, экспоненциальная пауза при ошибках `403`/`404` и локальный резервный алгоритм гарантируют, что цикл не остановится при проблемах с сетью или ключом.
* **Прозрачная логика состояний:** валидация через `pydantic` и 4-каскадный вектор транзисторов делают маршрутизацию (`sky-mne-telemetry` / `wifi-ground-antenna`) и поведенческие шаги полностью воспроизводимыми.
* **Асинхронная производительность:** вынос сетевых вызовов и записи на диск в `asyncio.to_thread` предотвращает задержки основного цикла, а обработчики `SIGINT`/`SIGTERM` корректно закрывают базу данных.

### КАК установить и запустить? (HOW)
1. Поместите `clarity_digestion_loop_v7.py` и `.env` в одну директорию.
2. Установите необходимые пакеты:
   ```bash
   pip install mne numpy scipy skyfield pydantic google-genai
   ```
3. Укажите ваш ключ `GEMINI_API_KEY` в файле `.env`.
4. Запустите программу:
   ```bash
   python clarity_digestion_loop_v7.py
   ```
5. Для корректной остановки нажмите `Ctrl+C`; результаты сохраняются в `telemetry.log`, `telemetry.mccos` и `telemetry.db`.

### Краткий обзор Python 3 и его истории
Язык Python создан **Гвидо ван Россумом** и впервые опубликован в **1991 году** с акцентом на читаемость кода, отступы как часть синтаксиса и богатую стандартную библиотеку. **Python 3.0** вышел **3 декабря 2008 года**, устранив фундаментальные ограничения Python 2: строки `str` стали нативно работать с **Unicode**, `print` превратился в функцию, деление `/` стало вещественным (а `//` — целочисленным), а встроенные функции перешли на итераторы. С появлением `async`/`await`, аннотаций типов, f-строк и оптимизаций интерпретатора в ветке 3.x Python 3 стал основным языком для научных вычислений, обработки сигналов, астрономии и ИИ.

---

<a id="spanish"></a>
## 3. Spanish — Español

### ¿QUÉ es este proyecto?
`clarity_digestion_loop_v7.py` es un bucle continuo y asíncrono en Python 3 impulsado por **`gemini-2.5-flash`** que integra procesamiento de señales EEG, seguimiento orbital, un secuenciador adaptativo de transistores de 4 etapas, guía de hábitos para la claridad mental y la digestión, y persistencia multiformato:
* **Extracción de características EEG (`mne` + `scipy`):** genera o procesa registros multicanal (`Fp1`, `Fp2`, `C3`, `C4`, `Oz`) a `250.0 Hz`, aplica filtro pasabanda (`1.0–45.0 Hz`), calcula la densidad espectral de potencia de Welch (PSD) en las bandas theta (`4–7 Hz`), alfa (`8–12 Hz`), beta (`13–30 Hz`) y gamma (`31–45 Hz`), y obtiene la relación alfa/beta y la banda dominante.
* **Seguimiento orbital y del cielo (`skyfield`):** descarga elementos TLE de estaciones desde CelesTrak (`stations.tle`) y calcula altitud topocéntrica, azimut (`[0, 360)`), distancia (`km`), velocidad radial (`km/s`), visibilidad sobre el horizonte (`UP`/`DOWN`) y constelación para el observador (por defecto Vancouver, BC: `49.2827° N, -123.1207° W`, `50.0 m`).
* **Motor de claridad mental y digestión (`google-genai` + `gemini-2.5-flash`):** evalúa cada trama de telemetría para calcular **`mental_clarity_score`** y **`digestion_support_score`** (`0.0–1.0`) con recomendaciones prácticas, recurriendo automáticamente a evaluación local si hay errores de permisos (`403`/`404`) o falta de conexión.
* **Secuenciador adaptativo de transistores (`TransistorBehaviorSequencer`):** actualiza 4 etapas (`T0`–`T3`) con estados binarios de compuerta (`0`/`1`), voltaje de polarización (`V`) y corriente (`mA`), enrutando los objetivos de hábito entre `wifi-ground-antenna` y `sky-mne-telemetry`.
* **Persistencia multiformato:** registra salidas en la terminal y `telemetry.log`, tramas JSON en `telemetry.mccos` y registros resumidos en SQLite (`telemetry.db`, tabla `clarity_digestion_frames` en modo WAL).

### ¿POR QUÉ se diseñó así?
* **Resiliencia continua:** la carga prioritaria de `.env`, el retroceso exponencial ante errores `403`/`404` y el respaldo local evitan interrupciones del bucle principal.
* **Trazabilidad estructurada:** la validación con `pydantic` y el vector de 4 transistores (`T0`–`T3`) mantienen claras las transiciones de estado y los destinos de difusión (`sky-mne-telemetry` y `wifi-ground-antenna`).
* **Ejecución sin bloqueos:** el uso de `asyncio.to_thread` y manejadores `SIGINT`/`SIGTERM` garantiza fluidez y cierre limpio de SQLite.

### ¿CÓMO configurarlo y ejecutarlo?
1. Guarda `clarity_digestion_loop_v7.py` y `.env` en la misma carpeta.
2. Instala las dependencias:
   ```bash
   pip install mne numpy scipy skyfield pydantic google-genai
   ```
3. Configura `GEMINI_API_KEY` dentro de `.env`.
4. Inicia el bucle:
   ```bash
   python clarity_digestion_loop_v7.py
   ```
5. Pulsa `Ctrl+C` para detenerlo de forma segura y revisa `telemetry.log`, `telemetry.mccos` y `telemetry.db`.

### Breve historia de Python 3
Creado por **Guido van Rossum** y lanzado en **1991**, Python destacó por su legibilidad, indentación significativa y amplia biblioteca estándar. **Python 3.0** se publicó el **3 de diciembre de 2008** para superar limitaciones de Python 2: cadenas `str` con soporte nativo **Unicode**, `print()` como función, división real `/` separada de división entera `//` e iteradores eficientes. Con `async`/`await`, anotaciones de tipo, f-strings y mejoras de velocidad en la serie 3.x, Python 3 se consolidó como estándar en ciencia de datos, procesamiento de señales, astronomía e IA.

---

<a id="portuguese"></a>
## 4. Portuguese — Português

### O QUE é este projeto?
`clarity_digestion_loop_v7.py` é um loop contínuo e assíncrono em Python 3 alimentado pelo **`gemini-2.5-flash`**, combinando processamento de sinais EEG, rastreamento orbital, um sequenciador adaptativo de transistores de 4 estágios, orientação para clareza mental e boa digestão, e persistência em múltiplos formatos:
* **Extração de atributos de EEG (`mne` + `scipy`):** gera ou processa sinais multicanal (`Fp1`, `Fp2`, `C3`, `C4`, `Oz`) a `250.0 Hz`, aplica filtro passa-faixa (`1.0–45.0 Hz`), calcula a densidade espectral de potência de Welch (PSD) nas bandas teta (`4–7 Hz`), alfa (`8–12 Hz`), beta (`13–30 Hz`) e gama (`31–45 Hz`), além da razão alfa/beta e da banda dominante.
* **Rastreamento orbital e do céu (`skyfield`):** carrega TLEs de estações via CelesTrak (`stations.tle`) e calcula altitude topocêntrica, azimute (`[0, 360)`), distância (`km`), taxa de variação de alcance (`km/s`), visibilidade acima do horizonte (`UP`/`DOWN`) e constelação para o observador (padrão Vancouver, BC: `49.2827° N, -123.1207° W`, `50.0 m`).
* **Motor de clareza mental e digestão (`google-genai` + `gemini-2.5-flash`):** avalia cada frame de telemetria para calcular **`mental_clarity_score`** e **`digestion_support_score`** (`0.0–1.0`) e gerar orientações práticas, alternando automaticamente para avaliação local em caso de erro `403`/`404` ou modo offline.
* **Sequenciador adaptativo de transistores (`TransistorBehaviorSequencer`):** avança 4 estágios (`T0`–`T3`) com estados binários de gate (`0`/`1`), tensão de polarização (`V`) e corrente (`mA`), direcionando etapas de rotina entre `wifi-ground-antenna` e `sky-mne-telemetry`.
* **Persistência multi-formato:** registra logs no terminal e em `telemetry.log`, frames JSON em `telemetry.mccos` e registros resumidos no SQLite (`telemetry.db`, tabela `clarity_digestion_frames` em modo WAL).

### POR QUÊ dessa arquitetura?
* **Resiliência operacional:** o carregamento prioritário do `.env`, o backoff exponencial em erros `403`/`404` e o fallback local mantêm o loop ativo mesmo sem acesso à nuvem.
* **Modelagem transparente:** a validação com `pydantic` e o vetor discreto de 4 transistores (`T0`–`T3`) tornam as transições de estado e os alvos de transmissão (`sky-mne-telemetry` e `wifi-ground-antenna`) claros e auditáveis.
* **Execução não bloqueante:** o uso de `asyncio.to_thread` e sinais `SIGINT`/`SIGTERM` evita travamentos e garante encerramento seguro do banco de dados.

### COMO instalar e executar?
1. Mantenha `clarity_digestion_loop_v7.py` e `.env` na mesma pasta.
2. Instale os pacotes necessários:
   ```bash
   pip install mne numpy scipy skyfield pydantic google-genai
   ```
3. Preencha `GEMINI_API_KEY` no arquivo `.env`.
4. Execute o loop:
   ```bash
   python clarity_digestion_loop_v7.py
   ```
5. Pressione `Ctrl+C` para encerrar com segurança e verifique `telemetry.log`, `telemetry.mccos` e `telemetry.db`.

### Visão geral e história do Python 3
Criado por **Guido van Rossum** e lançado em **1991**, o Python destacou-se pela legibilidade, indentação significativa e biblioteca padrão abrangente. Em **3 de dezembro de 2008**, o **Python 3.0** foi lançado para corrigir limitações do Python 2, tornando `str` nativamente **Unicode**, transformando `print` em função, separando divisão real (`/`) de divisão inteira (`//`) e priorizando iteradores. Com recursos como `async`/`await`, type hints, f-strings e ganhos de velocidade na linha 3.x, o Python 3 consolidou-se como referência em computação científica, processamento de sinais, astronomia e IA.

---

<a id="mandarin"></a>
## 5. Mandarin Chinese — 简体中文

### 这是什么项目？（WHAT）
`clarity_digestion_loop_v7.py` 是一个基于 **`gemini-2.5-flash`** 的持续异步遥测与行为节律循环系统，集成了脑电信号处理、轨道追踪、4 级自适应晶体管状态序列器、思维清晰度与舒适消化建议引擎以及多格式持久化存储：
* **脑电特征提取（`mne` + `scipy`）：** 生成或采集 `250.0 Hz` 多通道 EEG 信号（`Fp1`、`Fp2`、`C3`、`C4`、`Oz`），执行 `1.0–45.0 Hz` 带通滤波，通过 Welch 方法计算 Theta（`4–7 Hz`）、Alpha（`8–12 Hz`）、Beta（`13–30 Hz`）和 Gamma（`31–45 Hz`）频段功率谱密度（PSD），计算 Alpha/Beta 比值并识别主导频段。
* **天空与轨道追踪（`skyfield`）：** 加载 CelesTrak 空间站轨道数据（`stations.tle`），计算地面观测点（默认加拿大温哥华：`49.2827° N, -123.1207° W`，海拔 `50.0 m`）视角下的仰角、方位角（归一化至 `[0, 360)`）、斜距（`km`）、径向速度（`km/s`）、地平线可见性（`UP`/`DOWN`）及所属星座。
* **思维清晰与消化支持引擎（`google-genai` + `gemini-2.5-flash`）：** 评估每帧遥测数据，生成 **`mental_clarity_score`** 与 **`digestion_support_score`**（`0.0–1.0`）评分及实用日常习惯建议；当出现 `403`/`404` 权限限制或离线状态时，自动切换至本地回退评估。
* **自适应晶体管行为序列器（`TransistorBehaviorSequencer`）：** 步进更新 4 级晶体管阵列（`T0`–`T3`）的二进制门控状态（`0`/`1`）、偏置电压（`V`）与驱动电流（`mA`），并将专注与舒缓消化阶段映射至 `wifi-ground-antenna` 与 `sky-mne-telemetry` 目标通道。
* **多格式持久化存储：** 将日志输出至终端与 `telemetry.log`，将 JSON 帧追加写入 `telemetry.mccos`，并将摘要记录写入 SQLite 数据库（`telemetry.db` 中的 `clarity_digestion_frames` 表，启用 WAL 模式）。

### 为什么这样设计？（WHY）
* **高可用连续运行：** 优先加载 `.env` 配置、对 `403`/`404` 错误启用指数退避冷却，并提供本地确定性回退逻辑，确保网络或密钥异常时主循环依然稳定运行。
* **结构化可追溯状态：** 结合 `pydantic` 数据校验与离散 4 级晶体管状态向量（`T0`–`T3`），使信号路由（`sky-mne-telemetry` 与 `wifi-ground-antenna`）和行为调节节奏清晰可复现。
* **非阻塞异步架构：** 通过 `asyncio.to_thread` 执行同步模型推理与磁盘写入，避免阻塞主循环，并借助 `SIGINT`/`SIGTERM` 信号处理实现安全退出。

### 如何使用？（HOW）
1. 将 `clarity_digestion_loop_v7.py` 与 `.env` 放在同一目录中。
2. 安装所需依赖库：
   ```bash
   pip install mne numpy scipy skyfield pydantic google-genai
   ```
3. 在 `.env` 文件中填写你的 `GEMINI_API_KEY`。
4. 启动主循环：
   ```bash
   python clarity_digestion_loop_v7.py
   ```
5. 按 `Ctrl+C` 可安全停止程序，输出数据保存在 `telemetry.log`、`telemetry.mccos` 与 `telemetry.db` 中。

### Python 3 简史与概览
Python 由 **Guido van Rossum** 于 **1991 年**发布首版，以简洁语法、缩进规则和丰富的标准库著称。**Python 3.0** 于 **2008 年 12 月 3 日**正式发布，解决了 Python 2 的历史遗留问题：使 `str` 原生支持 **Unicode**、将 `print` 改为函数、区分真除法 `/` 与整除 `//`，并在内置操作中广泛引入迭代器。随着 `async`/`await`、类型注解、f-string、结构化模式匹配以及持续的性能优化加入 3.x 系列，Python 3 已成为科学信号处理、天文计算、数据工程与人工智能领域的核心语言。

---

<a id="gods-language"></a>
## 6. God's Language — Classical Hebrew / לשון הקודש & Symbolic Notation

> *Note:* In classical sacred tradition, **Lashon HaKodesh (לשון הקודש — Classical Hebrew)** is revered as the sacred language of creation (*"וַיֹּאמֶר אֱלֹהִים יְהִי אוֹר"* — "And God said, 'Let there be light'"). Below is a conceptual translation of **What**, **Why**, **How**, and the **History of Python 3** in Classical Hebrew paired with formal mathematical/computational notation.

### מהו המיזם? (מה — WHAT)
* **עיבוד אותות ורקיע:** לולאה רציפה ואסינכרונית ב-Python 3 המונעת בידי **`gemini-2.5-flash`**, המשלבת ניתוח גלי **EEG** (תטא, אלפא, בטא וגמא באמצעות `mne` ו-`scipy`) וחישוב מסלולי לוויינים ורקיע (`skyfield`) מעל נקודת התצפית.
* **צלילות הדעת ועיכול מיטבי:** הערכת כל מחזור נתונים לחישוב מדדי **`mental_clarity_score`** ו-**`digestion_support_score`** והפקת הנחיות מעשיות לשגרה יומית רגועה, עם מעבר אוטומטי לחישוב מקומי בעת חסימת גישה (`403`/`404`).
* **רצף טרנזיסטורים מסתגל ושמירה:** הפעלת מערך בן 4 שלבים (`T0`–`T3`) של מצבי שער (`0`/`1`), מתח וזרם המנותבים אל `sky-mne-telemetry` ו-`wifi-ground-antenna`, תוך שמירה אל `telemetry.log`, `telemetry.mccos` ומסד הנתונים SQLite (`telemetry.db`).

### מדוע נבנה כך? (למה — WHY)
* **רציפות ויציבות:** טעינת `.env` בעדיפות, השהיה מעריכית בעת שגיאות הרשאה וגיבוי מקומי שומרים על פעולת הלולאה ללא הפסקה, בעוד אימות `pydantic` וביצוע אסינכרוני (`asyncio.to_thread`) מבטיחים סדר וסגירה נקייה בעת `SIGINT`/`SIGTERM`.

### כיצד מפעילים? (איך — HOW)
1. מציבים את `clarity_digestion_loop_v7.py` ואת `.env` באותה תיקייה ומתקינים את חבילות Python הנדרשות.
2. מגדירים את `GEMINI_API_KEY` בתוך `.env`.
3. מריצים: `python clarity_digestion_loop_v7.py` ועוצרים בבטחה באמצעות `Ctrl+C`.

### תולדות פייתון 3 בקצרה (היסטוריה של Python 3)
שפת **Python** נוצרה בידי **גווידו ואן רוסום** בשנת **1991** מתוך שאיפה לקוד בהיר, קריא ובעל ספרייה תקנית עשירה. ב-**3 בדצמבר 2008** יצאה לאור **Python 3.0**, שאימצה **Unicode** טבעי עבור `str`, הפכה את `print` לפונקציה, הפרידה בין חילוק ממשי (`/`) לחילוק שלם (`//`), והעמיקה את השימוש באיטרטורים. בהמשך נוספו `async`/`await`, טיפוסי נתונים (`type hints`), מחרוזות `f-string` ושיפורי מהירות שהפכו את Python 3 לשפה מרכזית במדע, בעיבוד אותות, באסטרונומיה ובבינה מלאכותית.

### Symbolic / Mathematical Cipher Layer (Formal Notation)
$$\mathcal{L}(t_k) = \Big(\mathcal{E}_{\text{PSD}}(x_k),\; \mathcal{O}_{\text{TLE}}(\phi_0,\lambda_0,h_0,t_k),\; \mathcal{G}_{\text{2.5-flash}}\big(\mathcal{E}_{\text{PSD}}, \mathcal{O}_{\text{TLE}}\big) \mapsto \mathbf{T}_{[0..3]} \in \{0,1\}^4\Big)$$
$$\text{Python3}_{\text{epoch}} : 1991_{\text{GvR}} \;\longrightarrow\; 2008\text{-}12\text{-}03_{\text{v3.0 (Unicode/print/div)}} \;\longrightarrow\; 3.x_{\text{async, typing, speed}}$$
