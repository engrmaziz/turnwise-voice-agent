"""HTTP surface: the call page, the audio socket, health, readiness, and metrics."""

import asyncio
import contextlib
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo

import structlog
from fastapi import FastAPI, Request, Response, WebSocket
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest
from pydantic import BaseModel

from dialogue.templates import load_templates
from models.asr_pool import AsrPool
from models.emotion_pool import EmotionScorer
from models.llm_client import LlmClient
from models.nlu_pool import NluScorer
from models.onnx_pool import TurnScorer
from models.tts_cache import TtsCache, warmup_cache, warmup_texts
from models.tts_pool import TtsPool, load_tts_pool
from models.vad_pool import VadEngine, VadPool
from pipeline.metrics import StageMetrics, build_stage_metrics
from pipeline.session import SessionStore
from pipeline.stages.audio_in import AudioInHandler
from server.access import bearer_matches
from server.config import Settings, get_settings
from server.log_setup import configure_logging
from server.maintenance import calendar_answers, keep_calendar, prepare_calendar
from server.pii import PiiRedactor
from server.playback import ClosedCallSnapshot
from server.telemetry import Tracing, start_tracing
from tools.calendar import CalendarError

_LOG = structlog.get_logger("server.app")


def new_audio_handler() -> AudioInHandler:
    return AudioInHandler()


def unavailable_vad() -> VadEngine:
    return VadPool.unavailable(timeout_ms=30)


class ModelsMissingError(RuntimeError):
    """``require_models`` is set and a speech model did not load."""


class ReadyResponse(BaseModel):
    ready: bool
    # What a caller would notice. Empty when ready.
    problems: list[str]


class HealthResponse(BaseModel):
    status: str
    service: str
    degraded_llm: bool = False
    degraded_tts: bool = False
    degraded_asr: bool = False


@dataclass(slots=True)
class AppContainer:
    """Process-owned dependencies. One container per ASGI app, injected into routes."""

    settings: Settings
    registry: CollectorRegistry
    metrics: StageMetrics
    sessions: SessionStore
    redactor: PiiRedactor
    tracing: Tracing | None = None
    closed_snapshots: deque[ClosedCallSnapshot] | None = None
    make_audio_handler: Callable[[], AudioInHandler] = field(default=new_audio_handler)
    vad_engine: VadEngine = field(default_factory=unavailable_vad)
    asr_pool: AsrPool | None = None
    turn_scorer: TurnScorer | None = None
    nlu_scorer: NluScorer | None = None
    llm_client: LlmClient | None = None
    tts_pool: TtsPool | None = None
    tts_cache: TtsCache | None = None
    emotion_scorer: EmotionScorer | None = None


class TurnwiseApp(FastAPI):
    """FastAPI app that carries a typed container instead of ``app.state``."""

    def __init__(
        self,
        container: AppContainer,
        lifespan: object,
    ) -> None:
        # Lifespan is a Starlette callable. The precise type is a contextmanager
        # factory; object keeps this constructor from depending on Starlette internals.
        super().__init__(title="Turnwise", lifespan=lifespan)  # type: ignore[arg-type]
        self.container = container


def create_app(settings: Settings | None = None) -> TurnwiseApp:
    """Build the ASGI app. Tracing starts in the lifespan, not at import."""
    resolved = settings if settings is not None else get_settings()
    registry = CollectorRegistry()
    metrics = build_stage_metrics(registry)
    vad_engine = _load_vad(resolved)
    asr_pool = _load_asr(resolved, metrics)
    turn_scorer = _load_turn(resolved)
    nlu_scorer = _load_nlu(resolved)
    emotion_scorer = _load_emotion(resolved)
    llm_client = _load_llm(resolved, metrics)
    load_templates()
    tts_pool = load_tts_pool(resolved)
    tts_cache = TtsCache(
        warmup_texts=frozenset(warmup_texts(resolved)), max_entries=resolved.tts_cache_max_entries
    )
    warmup_cache(tts_cache, tts_pool, resolved)
    container = AppContainer(
        settings=resolved,
        registry=registry,
        metrics=metrics,
        sessions=SessionStore(
            on_barge_in=lambda: metrics.barge_in.inc(),
            timezone=ZoneInfo(resolved.clinic_timezone),
        ),
        redactor=PiiRedactor(resolved),
        closed_snapshots=deque(maxlen=64),
        vad_engine=vad_engine,
        asr_pool=asr_pool,
        turn_scorer=turn_scorer,
        nlu_scorer=nlu_scorer,
        llm_client=llm_client,
        tts_pool=tts_pool,
        tts_cache=tts_cache,
        emotion_scorer=emotion_scorer,
    )

    if resolved.require_models and (missing := _missing_models(container)):
        raise ModelsMissingError(
            f"not loaded: {', '.join(missing)}. Run python scripts/download_models.py and set "
            "TURNWISE_ASR_BACKEND=zipformer and TURNWISE_TTS_BACKEND=piper."
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        configure_logging(container.settings, container.redactor)
        container.tracing = start_tracing(container.settings)
        try:
            await asyncio.to_thread(prepare_calendar, container.settings)
        except CalendarError as exc:
            # Calls still work up to the calendar, then go to a person. /ready says so.
            _LOG.error("calendar_unavailable", error=str(exc))
        upkeep = asyncio.create_task(keep_calendar(container.settings), name="calendar-upkeep")
        try:
            yield
        finally:
            upkeep.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await upkeep
            if container.llm_client is not None:
                container.llm_client.close()
            tracing = container.tracing
            container.tracing = None
            if tracing is not None:
                tracing.shutdown()
            engine = container.vad_engine
            if engine is not None:
                engine.close()
            pool = container.asr_pool
            if pool is not None:
                pool.close()
            scorer = container.turn_scorer
            if scorer is not None:
                scorer.close()
            nlu = container.nlu_scorer
            if nlu is not None:
                nlu.close()
            tts = container.tts_pool
            if tts is not None:
                tts.close()
            emotion = container.emotion_scorer
            if emotion is not None:
                emotion.close()

    app = TurnwiseApp(container=container, lifespan=lifespan)
    client_dir = Path(__file__).resolve().parent.parent / "client"

    @app.websocket(resolved.ws_path)
    async def audio_socket(websocket: WebSocket) -> None:
        from server.ws import handle_audio_socket

        await handle_audio_socket(websocket, app.container)

    for route, filename in _CLIENT_FILES.items():
        app.add_api_route(
            route,
            partial(_client_file, client_dir / filename),
            methods=["GET"],
            include_in_schema=False,
        )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        current = _container(request)
        return HealthResponse(
            status="ok",
            service=current.settings.service_name,
            degraded_llm=_degraded_llm(current),
            degraded_tts=_degraded_tts(current),
            degraded_asr=_degraded_asr(current),
        )

    @app.get("/ready", response_model=ReadyResponse)
    async def ready(request: Request, response: Response) -> ReadyResponse:
        """Can this process take a real call now? 503 keeps a load balancer away."""
        current = _container(request)
        problems = [f"{name} is not loaded" for name in _missing_models(current)]
        if not await asyncio.to_thread(calendar_answers, current.settings):
            problems.append("calendar does not answer")
        if len(current.sessions) >= current.settings.ws_max_sessions:
            problems.append("all lines are busy")
        if problems:
            response.status_code = 503
        return ReadyResponse(ready=not problems, problems=problems)

    @app.get("/metrics")
    async def metrics_route(request: Request) -> Response:
        current = _container(request)
        if not current.settings.metrics_enabled:
            return Response(status_code=404)
        header = request.headers.get("authorization", "")
        if not bearer_matches(current.settings.metrics_token, header):
            return Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})
        payload = generate_latest(current.registry)
        return Response(content=payload, media_type=CONTENT_TYPE_LATEST)

    return app


_CLIENT_FILES = {
    "/": "index.html",
    "/main.js": "main.js",
    "/audio.js": "audio.js",
    "/capture-worklet.js": "capture-worklet.js",
    "/style.css": "style.css",
}
_CLIENT_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-cache",
}


async def _client_file(path: Path) -> FileResponse:
    return FileResponse(path, headers=_CLIENT_HEADERS)


def _load_llm(settings: Settings, metrics: StageMetrics) -> LlmClient:
    backend = settings.llm_backend.strip()
    if backend in {"", "stub"}:
        client = LlmClient.unavailable(
            timeout_ms=settings.llm_timeout_ms,
            max_batch=settings.llm_max_batch,
        )
        client.queue_wait_observe = metrics.llm_queue_wait.observe
        return client
    try:
        if backend == "ollama":
            client = LlmClient.ollama(
                host=settings.llm_ollama_host,
                model=settings.llm_ollama_model,
                timeout_ms=settings.llm_timeout_ms,
                max_batch=settings.llm_max_batch,
            )
        else:
            raise ValueError(f"unknown llm_backend {backend}")
    except (OSError, FileNotFoundError, ValueError, RuntimeError) as exc:
        _LOG.warning("llm_load_failed", backend=backend, error=str(exc))
        client = LlmClient.unavailable(
            timeout_ms=settings.llm_timeout_ms,
            max_batch=settings.llm_max_batch,
        )
    client.queue_wait_observe = metrics.llm_queue_wait.observe
    client.on_timeout = metrics.llm_timeouts.inc
    client.seconds_observe = metrics.llm_seconds.observe
    return client


def _load_asr(settings: Settings, metrics: StageMetrics) -> AsrPool:
    backend = settings.asr_backend.strip()
    if backend in {"", "stub"}:
        return AsrPool.stub(settings, metrics)
    try:
        return AsrPool.load_real(settings, metrics)
    except ImportError:
        _LOG.warning("asr_import_failed", backend=backend)
        return AsrPool.unavailable(settings, metrics)
    except (OSError, FileNotFoundError, ValueError, RuntimeError) as exc:
        _LOG.warning("asr_load_failed", backend=backend, error=str(exc))
        return AsrPool.unavailable(settings, metrics)


def _load_turn(settings: Settings) -> TurnScorer:
    path = Path(settings.turn_onnx_path)
    if not path.is_file():
        return TurnScorer.unavailable(timeout_ms=settings.turn_timeout_ms)
    return TurnScorer.load(
        path,
        timeout_ms=settings.turn_timeout_ms,
        feature_dim=settings.turn_feature_dim,
        ngram=settings.turn_ngram,
    )


def _load_nlu(settings: Settings) -> NluScorer:
    path = Path(settings.nlu_model_path.strip())
    if not settings.nlu_model_path.strip() or not path.is_file():
        return NluScorer.unavailable(timeout_ms=settings.nlu_timeout_ms)
    bio = path.with_name("nlu_bio.onnx")
    if not bio.is_file():
        return NluScorer.unavailable(timeout_ms=settings.nlu_timeout_ms)
    return NluScorer.load(
        path,
        bio,
        timeout_ms=settings.nlu_timeout_ms,
        feature_dim=settings.nlu_feature_dim,
        ngram=settings.nlu_ngram,
    )


def _load_emotion(settings: Settings) -> EmotionScorer:
    if not settings.emotion_model_enabled:
        return EmotionScorer.stub(timeout_ms=settings.emotion_timeout_ms)
    path = Path(settings.emotion_model_path.strip())
    if not settings.emotion_model_path.strip() or not path.is_file():
        return EmotionScorer.stub(timeout_ms=settings.emotion_timeout_ms)
    return EmotionScorer.load(path, timeout_ms=settings.emotion_timeout_ms)


def _load_vad(settings: Settings) -> VadEngine:
    path = Path(settings.vad_onnx_path)
    if not path.is_file():
        return VadPool.unavailable(timeout_ms=settings.vad_timeout_ms)
    return VadPool.load(
        path,
        timeout_ms=settings.vad_timeout_ms,
        window_samples=settings.vad_window_samples,
        sample_rate_hz=settings.ws_sample_rate_hz,
    )


def _missing_models(container: AppContainer) -> list[str]:
    """Models without which a caller cannot hear or be heard."""
    missing = [] if container.vad_engine.available else ["speech detection"]
    if _degraded_asr(container):
        missing.append("speech recognition")
    if _degraded_tts(container):
        missing.append("voice")
    return missing


def _degraded_llm(container: AppContainer) -> bool:
    client = container.llm_client
    return client is None or not client.available


def _degraded_tts(container: AppContainer) -> bool:
    backend = container.settings.tts_backend.strip()
    pool = container.tts_pool
    return backend in {"", "stub"} or pool is None or not pool.available


def _degraded_asr(container: AppContainer) -> bool:
    backend = container.settings.asr_backend.strip()
    pool = container.asr_pool
    if backend in {"", "stub"}:
        return True
    return pool is None or pool.backend != backend


def _container(request: Request) -> AppContainer:
    app = request.app
    if not isinstance(app, TurnwiseApp):
        raise RuntimeError("Turnwise routes mounted on an unexpected ASGI app")
    return app.container
