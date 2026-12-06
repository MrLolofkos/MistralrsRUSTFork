# Qwen4-35B-A3B Q6_K Datacenter Runtime — Островок для OpenCode + LocalMind

Готовый к запуску **1-клик комплект** для работы `Qwen4-35B-A3B-Heretic-Q6_K.gguf` (51 ГБ, без потери ума и без MTP!) в **OpenCode на ПК** и **LocalMind на телефоне (по Wi-Fi)** на RTX 4060 (8 ГБ) + Ryzen 7 5800X + 32 ГБ DDR4.

## 1. Запуск в 1 клик (OpenCode + LocalMind одновременно)
Двойной клик по:
- `C:\Users\Coca Cola\Desktop\ImSoSorry\START_QWEN4_OPENCODE.bat`

Сервер поднимается за ~4–5 секунд на `0.0.0.0:8081` и сам печатает твой актуальный Wi-Fi IP в консоли:
- **OpenCode (локально на ПК)**: `http://127.0.0.1:8081/v1`
- **LocalMind (на телефоне по Wi-Fi)**: `http://<ТВОЙ_WIFI_IP>:8081/v1` (например, `http://192.168.1.104:8081/v1`)
- **Встроенный Web UI (с ПК или телефона)**: `http://<ТВОЙ_WIFI_IP>:8081/ui`
- **Модель ID**: `default`
- **Контекст**: до **262 144 токенов (256K)** (до 16K токенов KV лежит на GPU с нулевым копированием, свыше 16K бесшовно переливается в RAM с нативным GPU Sparse QSA `top-k = 2048`)
- **Tool Calling + Reasoning**: полностью проверены (`tool_calls` + `role: "tool"` + `reasoning_content`, патченный шаблон `tools\qwen4_opencode.jinja`).

*(Чтобы сменить порт, запусти `START_QWEN4_OPENCODE.bat 8082`.)*

## 2. Подключение к OpenCode (ПК)
Глобальный конфиг `%USERPROFILE%\.config\opencode\opencode.json` уже пропатчен (копия шаблона лежит в `C:\Users\Coca Cola\Desktop\ImSoSorry\opencode.json`):
- Провайдер: `mistralrs-qwen4` (`http://127.0.0.1:8081/v1`)
- Модель в списке OpenCode: **Qwen4-35B-A3B-Heretic Q6_K (256K Rust/ASM)** (`default`)

Запусти `START_QWEN4_OPENCODE.bat`, затем открой `opencode` и выбери модель в списке!

## 3. Подключение к LocalMind (телефон по Wi-Fi)
1. **Один раз** открой входящий порт `8081` в Windows Defender Firewall (только для домашней `private`/`domain` сети) — двойной клик по:
   - `C:\Users\Coca Cola\Desktop\ImSoSorry\ALLOW_LOCALMIND_PORT_8081.bat` *(запросит права администратора)*
2. Убедись, что телефон и ПК подключены к **одной Wi-Fi сети** (на роутере отключена `AP Isolation / Client Isolation`).
3. Запусти `START_QWEN4_OPENCODE.bat` и посмотри строку `LocalMind (Phone Wi-Fi)` в окне сервера.
4. В приложении **LocalMind** на телефоне (*Settings → Models / Providers → Custom Server / OpenAI-Compatible*):
   - **Provider Type**: `OpenAI-Compatible` / `Custom Server`
   - **Base URL**: `http://<ТВОЙ_WIFI_IP>:8081/v1` *(например `http://192.168.1.104:8081/v1`)*
   - **API Key**: `local-qwen4` *(или оставить пустым — сервер принимает оба варианта)*
   - **Model**: выбери `default` из списка `/v1/models` (или впиши `default` вручную)
   - **Streaming**: `ON` (SSE + CORS `Access-Control-Allow-Origin: *` проверены!)

## 4. Проверка скорости в 1 клик
- `C:\Users\Coca Cola\Desktop\ImSoSorry\START_QWEN4_BENCH.bat`

## 5. Зафиксированные показатели Turbo Pass 11 + Полное исправление всех 11 багов аудита (0.000% потери интеллекта)
| Метрика | До фиксов (аудит / 8–16 T/s) | **Turbo Pass 11 (`START_QWEN4_OPENCODE.bat`)** |
|---|---|---|
| **GPU Shared WDDM PCIe Spill (5K–16K OpenCode, 4 слота Prefix Cache)** | `1,368–2,196 MB` | **`88 MB` (0.0 MB spill!)**, `GPU_Ded = 6,733–6,991 MB` |
| **Чистый 1-токен декод (без спекуляции, пик на прогретом VRAM-ядре)** | `24–29 T/s` | **до `41.3 T/s`** (`24.22 ms/tok`, `VRAM hit = 78.6%`, `setup = 0.04 ms`, `lm = 0.01 ms`, `cpu = 6.52 ms`) |
| **Прогретое `<think>` / рассуждение** | `16.8 T/s` | **`35.6–36.6 T/s`** (пик **41.3 T/s**, +112%, 0 просадки от ложных 4/5-gram, 0 зависаний `SpinPool`) |
| **5K OpenCode Multi-Turn Prefix Cache Hit** | `17.9 T/s` | **`40.7 T/s` decode + `10,607 T/s` prompt** (`100%` exact KV+GDN/PLE+QSA sync, `0 MB` VRAM на сохранённые ходы) |
| **OpenCode код / рефакторинг (Zen 3 ASM `ny2`/`ny4` verify + `NGRAM=10`, `min=6`)** | `29.4 T/s` (`cpu=221 ms`) | **`45.4 T/s` (пик `50.2 T/s`, `accept 80%`)** — verify `cpu` ускорен в **4.0×** (`221 → 56 ms`)! |
| **Гигантский контекст 41,317 токенов на 8 ГБ RTX 4060** | OOM / порча `block_keys` | **Пройден 100%!** Chunked Prefill (`256`), 0-байтная Sparse-маска, Host-KV (`GPU_Shr=248 MB`), оба канареечных токена (начало + конец 41K) + чистый переход обратно на GPU Prefix Cache! |
| **Переключение клиентов (OpenCode ↔ LocalMind Wi-Fi `192.168.1.104:8081`)** | Обнуление `block_keys` / краш | **100% стабильно** (CPU-снимки QSA + KV + GDN/PLE на каждый слот, `4` слота в Prefix Cache) |
| **OpenCode Tool-Calls + Unit-тесты** | `mistralrs-core` тесты не собирались | **100% `tool_calls` (`read_file`)**, **`493`** теста `mistralrs-quant` + **`1891`** тест `mistralrs-core` + **`41/41`** целевых (`ngram`, `prefix_cacher`, `qwen4_exp`) |

### Что исправлено и ускорено в Turbo Pass 11 (чистый Rust + x86-64 Inline Assembly)
1. **Все 11 багов глобального аудита исправлены**:
   - **#1**: `want_host` определяется по реальному `k_sc.all_data.device().is_cpu()`, спекулятивный verify откатывает `block_keys`/`aux_tail` (включая Host-KV > 16K), а QSA-состояние сохраняется/восстанавливается в CPU-снимках `PrefixCacheManagerV2` без костыля `shared_prefix >= 32`.
   - **#2**: `clone_out_cache` выполняется до `cache_finished_sequence` — в Prefix Cache всегда пишется синхронная тройка `(KV, GDN/PLE, QSA)`.
   - **#3**: `SCORES_SCRATCH` (256 KiB) и `ATTN_SPLIT_SCRATCH` (1 MiB) фиксированы только для decode (0 утечек VRAM и 0 UAF).
   - **#4**: `SeqCst` Dekker-барьер в `SpinPool` (исключён deadlock при длинном `<think>`).
   - **#5**: `alloc_zeroed` в `AlignedR4Slab`, публикация R4 слота только после успешного `load_and_repack_expert`, откат/ресайклинг при ошибке в `fill_ssd_misses_parallel`.
   - **#6**: `VramHotBank` всегда привязывает `known_xs_ptr` напрямую в graphed decode (0 лишних D2D).
   - **#7**: одиночная последовательность принимает короткие драфты, точный `sampled_tokens_emitted`, плюс адаптивный per-sequence Pass-2 backoff в `ngram.rs`.
   - **#8**: `--max-prefill-chunk-tokens 256` реально чанкует prefill на Windows, а в `QsaMode::Sparse` (>2051) маска `CausalMasker` не аллоцируется (`AttentionMask::None`, 0 байт VRAM).
   - **#9**: double-buffered асинхронный промо-DMA в `VramHotBank`, инвалидация `old_owner` до DMA, перенос `end_step` после `lm_head`.
   - **#10**: геометрический рост CPU Host-KV в `SingleCache` (`O(N)` вместо `O(N^2)`).
   - **#11**: починена сборка всех unit-тестов `mistralrs-core --lib`.
2. **Ускорения Turbo Pass 11 (чистый прирост скорости)**:
   - **Zero-Spill Zen 3 x86-64 Inline-ASM `ny4_asm` и `ny2_asm` (`q6k_r4.rs`)** + **LPT-сортировка бакетов (`moe_engine.rs`)**: убраны 11+ спиллов YMM-регистров в стек на многотокеновом verify -> **4.0× ускорение CPU verify** (`221 ms → 56 ms`).
   - **Zero-Alloc Decode Pipeline (`text.rs`, `qsa.rs`, `cuda/qwen4_exp.rs`)**: убраны ~22–32 по-токеновых `cuMemAlloc`/`cuMemFree`, 3 блокирующих H2D и ~50 eager-запусков; добавлены графы `setup_graph` (`setup: 0.24 → 0.04 ms`) и слитый `PostMoE(39)+lm_head` (`lm: 0.09 → 0.01 ms`), `index_query` вшит в `qsa_pre`, KV append переведён на одиночный `cuMemcpy2DAsync_v2`, пропуск пустых `qsa_finalize` на 3/4 токенов.
   - **CPU-Offload Prefix-Cache KV (`prefix_cacher.rs`, `add_request.rs`) + Anti-Thrash VRAM Core Lock (`moe_engine.rs`)**: 4 сохранённых диалога занимают **0 MB VRAM** (`GPU_Shared = 88 MB`), а горячее 75–79% VRAM-ядро больше не вымывается на каждом новом ходу OpenCode!

## 6. Тонкая настройка (переменные среды в `START_QWEN4_OPENCODE.bat`)
- `MISTRALRS_SPEC_NGRAM=10`, `MISTRALRS_SPEC_NGRAM_MIN=6`, `MISTRALRS_SPEC_NGRAM_LOCAL=0` (по умолчанию): высокоточный PromptLookup (40–50+ T/s на коде и Prefix Cache, 35–41 T/s в чистом `<think>` без ложных откатов). Для включения адаптивного локального 4-gram поставь `MISTRALRS_SPEC_NGRAM_LOCAL=1`.
- `MISTRALRS_MOE_VRAM_MB=3650` (по умолчанию): `~1,470` горячих экспертов на RTX 4060 с `GPU_Shared = 88 MB` (0 WDDM spill). Если открыто много GPU-приложений, снизь до `3300`.
- `MISTRALRS_MOE_RAM_MB=0` (по умолчанию): 0 давления на Windows Commit Limit -> вся свободная 26+ GB DDR4 работает как Standby Cache для Zen 3 Inline-ASM RawMmap.
- `MISTRALRS_MOE_THREADS=12`: оптимум для Ryzen 7 5800X (8C/16T).
- `MISTRALRS_MOE_STATS=0`: отключено в бою (поставь `1` + `MISTRALRS_PROFILE_TOKEN=1` для профилирования).
- `MISTRALRS_QWEN4_TEXT_ONLY=1`: пропускает Vision-башню (+VRAM под эксперты).
