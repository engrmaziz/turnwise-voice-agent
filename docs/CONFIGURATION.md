# Configuration

Every setting is an environment variable, or a line in `.env`. Values are checked at
startup, and a bad one stops the server with a message that names it.

Generated from `server/config.py` by `python -m scripts.config_doc`.

| Variable | Default | Meaning |
|---|---|---|
| `TURNWISE_SERVICE_NAME` | `turnwise` |  |
| `TURNWISE_LOG_LEVEL` | `INFO` |  |
| `TURNWISE_LOG_JSON` | `false` |  |
| `TURNWISE_HTTP_HOST` | `127.0.0.1` |  |
| `TURNWISE_HTTP_PORT` | `8000` |  |
| `TURNWISE_ACCESS_TOKEN` | empty | Shared secret a client sends in its hello message. Empty accepts any caller. |
| `TURNWISE_METRICS_TOKEN` | empty | Bearer token for /metrics. Empty leaves it open. |
| `TURNWISE_ALLOW_OPEN_ACCESS` | `false` | Listening beyond this machine needs access_token, unless this says otherwise. |
| `TURNWISE_ALLOWED_ORIGINS` | empty | Origins of other sites allowed to open a call, comma separated. |
| `TURNWISE_REQUIRE_MODELS` | `false` | Stop at startup if a speech model is missing, instead of answering with stubs. |
| `TURNWISE_STAGE_QUEUE_MAXSIZE` | `100` | Two seconds of 20 ms frames, then two more of waiting, before a call is dropped because the machine cannot keep up. |
| `TURNWISE_STAGE_PUT_TIMEOUT_S` | `2.0` |  |
| `TURNWISE_OTEL_ENABLED` | `false` |  |
| `TURNWISE_OTEL_ENDPOINT` | `http://localhost:4317` |  |
| `TURNWISE_OTEL_INSECURE` | `true` |  |
| `TURNWISE_OTEL_EXPORT_TIMEOUT_S` | `5.0` |  |
| `TURNWISE_OTEL_MAX_QUEUE_SIZE` | `2048` |  |
| `TURNWISE_METRICS_ENABLED` | `true` |  |
| `TURNWISE_PII_HASH_KEY` | empty |  |
| `TURNWISE_PII_FIELDS` | `patient_name,name,dob,date_of_birth,phone` |  |
| `TURNWISE_WS_PATH` | `/v1/audio` |  |
| `TURNWISE_WS_SAMPLE_RATE_HZ` | `16000` |  |
| `TURNWISE_WS_FRAME_MS` | `20` |  |
| `TURNWISE_WS_MAX_SESSIONS` | `8` |  |
| `TURNWISE_WS_HELLO_TIMEOUT_S` | `10.0` |  |
| `TURNWISE_WS_IDLE_TIMEOUT_S` | `30.0` |  |
| `TURNWISE_WS_MAX_CALL_S` | `1800.0` |  |
| `TURNWISE_WS_CAPTIONS_ENABLED` | `true` |  |
| `TURNWISE_BENCH_WARMUP` | `5` |  |
| `TURNWISE_BENCH_SAMPLES` | `20` |  |
| `TURNWISE_BENCH_TIMEOUT_S` | `30.0` |  |
| `TURNWISE_BENCH_RESULTS_DIR` | `docs/results/bench` |  |
| `TURNWISE_BENCH_MARKDOWN_PATH` | `docs/benchmarks.md` |  |
| `TURNWISE_BENCH_ADR_PATH` | `docs/adr/ADR-004-hardware-tier.md` |  |
| `TURNWISE_BENCH_WHISPER_MODEL` | empty |  |
| `TURNWISE_BENCH_LLM_COMMAND` | empty |  |
| `TURNWISE_WS_ALLOWED_SAMPLE_RATES` | `8000,16000,48000` |  |
| `TURNWISE_VAD_WINDOW_SAMPLES` | `512` |  |
| `TURNWISE_VAD_SPEECH_THRESHOLD` | `0.5` |  |
| `TURNWISE_VAD_SPEECH_START_MS` | `200` |  |
| `TURNWISE_VAD_PREROLL_MS` | `500` |  |
| `TURNWISE_VAD_MAX_UTTERANCE_MS` | `15000` |  |
| `TURNWISE_VAD_TIMEOUT_MS` | `30` |  |
| `TURNWISE_VAD_ONNX_PATH` | `models/weights/silero_vad.onnx` |  |
| `TURNWISE_NO_INPUT_MS` | `8000` |  |
| `TURNWISE_NO_INPUT_MAX` | `3` |  |
| `TURNWISE_AUDIO_SILENCE_RMS` | `0.005` |  |
| `TURNWISE_AUDIO_SILENCE_WINDOW_S` | `3.0` |  |
| `TURNWISE_AUDIO_CLIP_FRACTION` | `0.01` |  |
| `TURNWISE_AUDIO_CLIP_PEAK` | `32760` |  |
| `TURNWISE_ASR_BACKEND` | empty |  |
| `TURNWISE_ASR_ZIPFORMER_ENCODER_PATH` | `models/weights/zipformer/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx` |  |
| `TURNWISE_ASR_ZIPFORMER_DECODER_PATH` | `models/weights/zipformer/decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx` |  |
| `TURNWISE_ASR_ZIPFORMER_JOINER_PATH` | `models/weights/zipformer/joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx` |  |
| `TURNWISE_ASR_ZIPFORMER_TOKENS_PATH` | `models/weights/zipformer/tokens.txt` |  |
| `TURNWISE_ASR_ZIPFORMER_BPE_MODEL_PATH` | `models/weights/zipformer/bpe.model` |  |
| `TURNWISE_ASR_WHISPER_MODEL_PATH` | `models/weights/whisper/tiny.en` |  |
| `TURNWISE_ASR_POOL_SLOTS` | `1` |  |
| `TURNWISE_ASR_FINISH_TIMEOUT_MS` | `1000` |  |
| `TURNWISE_ASR_SETTLE_MS` | `160` | After this much silence the recognizer is asked for the whole text at once, so the endpointer judges the last word and not the one before it. |
| `TURNWISE_NUMBER_MODEL_PATH` | `models/weights/parakeet/model.int8.onnx` | Listens again to a phone number and may only answer in digits. Empty turns it off. |
| `TURNWISE_NUMBER_TOKENS_PATH` | `models/weights/parakeet/tokens.txt` |  |
| `TURNWISE_NUMBER_THREADS` | `2` |  |
| `TURNWISE_NUMBER_TIMEOUT_MS` | `800` |  |
| `TURNWISE_ASR_STUB_TRANSCRIPT` | `book tuesday at two thirty` |  |
| `TURNWISE_HOTWORD_SCORE` | `2.0` |  |
| `TURNWISE_CLINIC_TIMEZONE` | `America/New_York` |  |
| `TURNWISE_CLINIC_NAME` | `Turnwise Clinic` |  |
| `TURNWISE_DOCTOR_ROSTER_PATH` | `data/doctors.txt` |  |
| `TURNWISE_CLINIC_OPEN_HOUR` | `9` |  |
| `TURNWISE_CLINIC_CLOSE_HOUR` | `17` |  |
| `TURNWISE_CLINIC_SLOT_MINUTES` | `30` |  |
| `TURNWISE_CLINIC_SCHEDULE_DAYS` | `60` |  |
| `TURNWISE_CLINIC_CLOSED_DATES` | empty | Holidays and other closed days, as ISO dates separated by commas. |
| `TURNWISE_CLINIC_SCHEDULE_SEED` | `true` | Fill the calendar from clinic hours. Turn off when another system owns the slots. |
| `TURNWISE_DATA_RETENTION_DAYS` | `90` | Visits, people, and callback requests older than this are deleted. 0 keeps them. |
| `TURNWISE_ITN_TIMEOUT_S` | `0.5` |  |
| `TURNWISE_ENDPOINT_DIGIT_PATIENCE_MS` | `1000` |  |
| `TURNWISE_ENDPOINT_DIGIT_HARD_MS` | `2000` |  |
| `TURNWISE_ENDPOINT_HARD_SILENCE_MS` | `1200` |  |
| `TURNWISE_ENDPOINT_HIGH_P` | `0.85` |  |
| `TURNWISE_ENDPOINT_HIGH_SILENCE_MS` | `200` |  |
| `TURNWISE_ENDPOINT_MID_P` | `0.5` |  |
| `TURNWISE_ENDPOINT_MID_SILENCE_MS` | `500` |  |
| `TURNWISE_ENDPOINT_DEFAULT_SILENCE_MS` | `800` |  |
| `TURNWISE_TURN_MODEL_ENABLED` | `false` |  |
| `TURNWISE_TURN_TIMEOUT_MS` | `20` |  |
| `TURNWISE_TURN_ONNX_PATH` | `models/weights/turn_complete.onnx` |  |
| `TURNWISE_TURN_FEATURE_DIM` | `256` |  |
| `TURNWISE_TURN_NGRAM` | `3` |  |
| `TURNWISE_BARGE_IN_MIN_SPEECH_MS` | `250` |  |
| `TURNWISE_BACKCHANNEL_MAX_MS` | `400.0` |  |
| `TURNWISE_BACKCHANNEL_PHRASES` | `mm-hmm,mhm,uh-huh,yeah,ok,okay` |  |
| `TURNWISE_NLU_MODEL_PATH` | empty |  |
| `TURNWISE_NLU_TIMEOUT_MS` | `40` |  |
| `TURNWISE_NLU_MIN_INTENT_CONFIDENCE` | `0.6` |  |
| `TURNWISE_NLU_FEATURE_DIM` | `256` |  |
| `TURNWISE_NLU_NGRAM` | `3` |  |
| `TURNWISE_PHONETIC_MIN_SCORE` | `0.75` |  |
| `TURNWISE_PHONETIC_MARGIN` | `0.03` |  |
| `TURNWISE_PHONETIC_OFFER_SCORE` | `0.72` |  |
| `TURNWISE_REPAIR_MARKERS` | `no,sorry,i mean,actually` |  |
| `TURNWISE_REPAIR_MODALITY_AFTER` | `2` |  |
| `TURNWISE_REPAIR_HANDOFF_AFTER` | `3` |  |
| `TURNWISE_TOOL_FILLER_AFTER_MS` | `300` |  |
| `TURNWISE_TOOL_HARD_TIMEOUT_MS` | `1500` |  |
| `TURNWISE_TOOL_RETRY_LIMIT` | `1` |  |
| `TURNWISE_CONFIRM_EXPLICIT_BELOW` | `0.8` |  |
| `TURNWISE_URGENT_KEYWORDS` | `chest pain,chest pains,chest hurts,chest… (50 phrases)` |  |
| `TURNWISE_CRISIS_KEYWORDS` | `suicidal,suicide,kill myself,killing mys… (10 phrases)` |  |
| `TURNWISE_EMERGENCY_NUMBER` | `911` |  |
| `TURNWISE_CRISIS_NUMBER` | `988` |  |
| `TURNWISE_HANDOFF_WEBHOOK_URL` | empty | Callback requests are always saved in the database. Set this to also POST them. |
| `TURNWISE_HANDOFF_WEBHOOK_TIMEOUT_MS` | `3000` |  |
| `TURNWISE_PARAPHRASE_ENABLED` | `false` | Let the LLM reword simple questions. Never readbacks, safety lines, or facts. |
| `TURNWISE_PARAPHRASE_MAX_CHARS` | `180` |  |
| `TURNWISE_FAQ_MIN_SCORE` | `0.5` |  |
| `TURNWISE_FAQ_PATH` | `data/faq.md` |  |
| `TURNWISE_CALENDAR_DB_PATH` | `data/turnwise.sqlite` |  |
| `TURNWISE_LLM_TIMEOUT_MS` | `2000` |  |
| `TURNWISE_LLM_BACKEND` | empty |  |
| `TURNWISE_LLM_OLLAMA_HOST` | `http://127.0.0.1:11434` |  |
| `TURNWISE_LLM_OLLAMA_MODEL` | `qwen3.5:4b` |  |
| `TURNWISE_TTS_BACKEND` | empty |  |
| `TURNWISE_TTS_PIPER_ONNX_PATH` | `models/weights/piper/en_US-amy-low.onnx` |  |
| `TURNWISE_TTS_PIPER_CONFIG_PATH` | `models/weights/piper/en_US-amy-low.onnx.json` |  |
| `TURNWISE_TTS_VOICE` | `default` |  |
| `TURNWISE_TTS_SPEED` | `1.0` |  |
| `TURNWISE_TTS_DIGIT_SPEED` | `0.85` |  |
| `TURNWISE_TTS_FRAME_MS` | `20` |  |
| `TURNWISE_TTS_FIRST_CHUNK_MIN_WORDS` | `4` |  |
| `TURNWISE_TTS_LATER_MIN_WORDS` | `8` |  |
| `TURNWISE_TTS_MAX_HOLD_MS` | `400` |  |
| `TURNWISE_TTS_TIMEOUT_MS` | `2000` |  |
| `TURNWISE_TTS_LEAD_MS` | `300` |  |
| `TURNWISE_TTS_ABBREV` | `dr.,mr.,mrs.,ms.,st.,e.g.,i.e.,p.m.,a.m.` |  |
| `TURNWISE_TTS_CACHE_MAX_ENTRIES` | `256` |  |
| `TURNWISE_EMOTION_MODEL_PATH` | empty |  |
| `TURNWISE_EMOTION_MODEL_ENABLED` | `false` |  |
| `TURNWISE_EMOTION_TIMEOUT_MS` | `80` |  |
| `TURNWISE_SENTIMENT_ENABLED` | `true` |  |
| `TURNWISE_SENTIMENT_MODEL_ENABLED` | `false` |  |
| `TURNWISE_FRUSTRATION_THRESHOLD` | `0.65` |  |
| `TURNWISE_FRUSTRATION_TURNS` | `2` |  |
| `TURNWISE_TTS_FRUSTRATED_SPEED` | `0.9` |  |
| `TURNWISE_FUSE_W_AUDIO` | `0.4` |  |
| `TURNWISE_FUSE_W_TEXT` | `0.2` |  |
| `TURNWISE_FUSE_W_REPAIR` | `0.2` |  |
| `TURNWISE_FUSE_W_NO` | `0.1` |  |
| `TURNWISE_FUSE_W_BARGE` | `0.1` |  |
| `TURNWISE_EVAL_SCENARIO_DIR` | `evals/scenarios` |  |
| `TURNWISE_EVAL_TIME_SCALE` | `0.0` |  |
| `TURNWISE_EVAL_REALTIME_N` | `30` |  |
| `TURNWISE_EVAL_MATRIX_N` | `900` |  |
| `TURNWISE_EVAL_TEXT_INJECT` | `false` |  |
| `TURNWISE_ASR_COLLAPSE_TURNS` | `3` |  |
| `TURNWISE_ASR_COLLAPSE_CONF` | `0.3` |  |
| `TURNWISE_AUDIO_RETAIN` | `false` |  |
| `TURNWISE_AUDIO_RETAIN_S` | `0` |  |
| `TURNWISE_AUDIO_RETAIN_DIR` | `data/retain` |  |
| `TURNWISE_LOAD_N_MAX` | `16` |  |
| `TURNWISE_LLM_MAX_BATCH` | `1` |  |
