#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["fastapi>=0.115,<1", "httpx>=0.27,<1", "anyio>=4,<5", "PyYAML>=6,<7", "uvicorn>=0.30,<1"]
# ///
"""Small OpenAI/Anthropic-compatible gateway. Run: uv run uvicorn model_proxy:app --host 127.0.0.1 --port 15731."""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import math
import os
import secrets
import zlib
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

import anyio
import httpx
import yaml
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse


def config_path() -> Path:
    """Resolve once per application startup, independent of the launch directory."""
    override = os.getenv("MODEL_MAPPER_CONFIG")
    if override:
        return Path(override).resolve()
    return Path(__file__).with_name("model_proxy_config.yaml").resolve()


# config.yaml
"""
default_upstream: openai

upstreams:
  openai:
    base_url: https://api.openai.com/v1
    api_key: sk-xxxx
  deepseek:
    base_url: https://api.deepseek.com/v1
    api_key: sk-xxxx

# Explicit mappings override discovered models. Unmapped duplicate IDs prefer
# default_upstream, then the upstream order above. Duplicates also expose
# <upstream>/<model> IDs so clients can select either provider explicitly;
# those generated IDs never shadow explicit mappings or native model IDs.
# Explicit provider selectors never fall back to another upstream, even if
# model discovery fails. Bare IDs fail closed when ownership is uncertain.
# If a native ID conflicts with a provider selector, use an explicit mapping.
models:
  my_dpsk:
    upstream: deepseek
    model: deepseek-flash

# /v1/models returns virtual models immediately. Upstream models are refreshed
# in the background at this interval. Failed refreshes retain the last good
# snapshot. With discovery enabled, unlisted bare IDs return 404 (503 if the
# catalog is incomplete), rather than being forwarded to a guessed upstream.
# Disable discovery only for intentional default-upstream passthrough.
model_cache:
  enabled: true
  ttl_seconds: 1800
  request_timeout_seconds: 10

# Watch the YAML (Python code and environment changes require a process restart).
# Disabling the watcher takes effect immediately; restart to enable it again.
config_watch:
  enabled: true
  interval_seconds: 1
  settle_seconds: 0.5

# Optional authentication for clients of this proxy.
auth:
  api_key: sk-xxxx
"""


class LogFormatter(logging.Formatter):
    """Pad the level like uvicorn does so both kinds of line start at the same column."""

    def format(self, record: logging.LogRecord) -> str:
        record.levelprefix = f"{record.levelname}:".ljust(10)
        return super().format(record)


logger = logging.getLogger("model_proxy")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(LogFormatter("%(levelprefix)s%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(os.getenv("MODEL_MAPPER_LOG_LEVEL", "INFO").upper())
    # Do not print twice once uvicorn takes over the root logger.
    logger.propagate = False


def decompress_body(content: bytes, encoding: str | None) -> bytes:
    """Best-effort undo of Content-Encoding, for logging only.

    Bodies are streamed through untouched, so what we hold is still compressed;
    logging those bytes raw makes journald store "[NNB blob data]" instead of text
    and hides upstream errors. Returns `content` itself when it cannot decode.
    """
    if not encoding:
        return content
    try:
        if encoding.lower() in ("gzip", "x-gzip"):
            return gzip.decompress(content)
        if encoding.lower() == "deflate":
            try:
                return zlib.decompress(content)
            except zlib.error:
                # Servers disagree on whether deflate means zlib or a raw stream.
                return zlib.decompress(content, -zlib.MAX_WBITS)
    except (OSError, EOFError, zlib.error):
        return content
    return content


def body_snippet(content: bytes, limit: int = 300, encoding: str | None = None) -> str:
    raw = decompress_body(content, encoding)
    text = raw[:limit].decode("utf-8", "replace")
    # Control bytes (NUL, newlines) are what make journalctl print a blob marker.
    text = " ".join("".join(char if char.isprintable() else " " for char in text).split())
    if len(raw) > limit:
        text += "..."
    if raw is content and encoding:
        text = f"[{encoding} encoded] {text}"
    return text


def positive_number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value) and value > 0
    except OverflowError:
        return False


def load_config(path: Path, *, content: bytes | None = None) -> dict[str, Any]:
    """Validate the exact snapshot that was observed by the file watcher."""
    config = yaml.safe_load(path.read_bytes() if content is None else content)
    if not isinstance(config, dict):
        raise RuntimeError("Configuration root must be a mapping")

    upstreams = config.get("upstreams")
    default_upstream = config.get("default_upstream")
    sections = {}
    for name in ("models", "auth", "model_cache", "config_watch"):
        value = config.get(name)
        if value is None:
            value = {}
        if not isinstance(value, dict):
            raise RuntimeError(f"{name} must be a mapping")
        sections[name] = value
    models = sections["models"]
    auth = sections["auth"]
    cache = sections["model_cache"]
    watch = sections["config_watch"]
    if not isinstance(upstreams, dict) or not upstreams:
        raise RuntimeError("upstreams must define at least one upstream")
    if not isinstance(default_upstream, str) or default_upstream not in upstreams:
        raise RuntimeError("default_upstream must reference an existing upstream")
    if "api_key" in auth and not isinstance(auth["api_key"], str):
        raise RuntimeError("auth.api_key must be a string")
    for name, section in (("model_cache", cache), ("config_watch", watch)):
        if "enabled" in section and not isinstance(section["enabled"], bool):
            raise RuntimeError(f"{name}.enabled must be a boolean")
    for name, section, key, default in (
        ("model_cache", cache, "ttl_seconds", 1800),
        ("model_cache", cache, "request_timeout_seconds", 10),
        ("config_watch", watch, "interval_seconds", 1),
        ("config_watch", watch, "settle_seconds", 0.5),
    ):
        if not positive_number(section.get(key, default)):
            raise RuntimeError(f"{name}.{key} must be a finite positive number")

    for name, upstream in upstreams.items():
        if not isinstance(name, str) or not name:
            raise RuntimeError("Upstream names must be nonempty strings")
        if (
            not isinstance(upstream, dict)
            or not isinstance(upstream.get("base_url"), str)
            or not upstream["base_url"].strip()
        ):
            raise RuntimeError(f"Upstream {name!r} must define a nonempty string base_url")
        try:
            url = httpx.URL(upstream["base_url"])
            parsed = urlsplit(upstream["base_url"])
            parsed.port  # Validate bracketed hosts and numeric port ranges too.
        except (httpx.InvalidURL, ValueError) as exc:
            raise RuntimeError(f"Upstream {name!r} base_url is invalid") from exc
        if url.scheme not in ("http", "https") or not url.host:
            raise RuntimeError(f"Upstream {name!r} base_url must be an absolute HTTP(S) URL")
        if not isinstance(upstream.get("api_key"), str):
            raise RuntimeError(f"Upstream {name!r} must define a string api_key")
        if any(ord(char) < 32 or ord(char) >= 127 for char in upstream["api_key"]):
            raise RuntimeError(f"Upstream {name!r} api_key contains invalid HTTP header characters")
        if not positive_number(upstream.get("timeout", 120.0)):
            raise RuntimeError(f"Upstream {name!r} timeout must be a finite positive number")
    for exposed_model, mapping in models.items():
        if not isinstance(exposed_model, str) or not exposed_model:
            raise RuntimeError("Model names must be nonempty strings")
        if not isinstance(mapping, dict):
            raise RuntimeError(f"Model mapping {exposed_model!r} must be a mapping")
        upstream = mapping.get("upstream")
        if not isinstance(upstream, str) or upstream not in upstreams:
            raise RuntimeError(f"Model mapping {exposed_model!r} references unknown upstream")
        if not isinstance(mapping.get("model"), str) or not mapping["model"]:
            raise RuntimeError(f"Model mapping {exposed_model!r} must define a nonempty string model")
    return config


@dataclass
class RuntimeState:
    """One configuration generation; requests never combine generations."""

    config: dict[str, Any]
    upstream_models: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    # Keep ownership knowledge separate from the currently advertised models.
    # Losing an advertisement must never reassign that ID to another provider.
    model_history: dict[str, set[str]] = field(default_factory=dict)
    selector_bindings: dict[str, tuple[str, str]] = field(default_factory=dict)
    cache_ready: asyncio.Event = field(default_factory=asyncio.Event)
    retired: asyncio.Event = field(default_factory=asyncio.Event)


def cache_enabled(cfg: dict[str, Any]) -> bool:
    return (cfg.get("model_cache") or {}).get("enabled", True)


def model_object(model_id: str, owned_by: str) -> dict[str, str]:
    return {"id": model_id, "object": "model", "owned_by": owned_by}


def upstream_order(state: RuntimeState) -> list[str]:
    default = state.config["default_upstream"]
    return [default, *(name for name in state.config["upstreams"] if name != default)]


def known_upstream_models(state: RuntimeState) -> dict[str, set[str]]:
    known: dict[str, set[str]] = {}
    for name in state.config["upstreams"]:
        if name in state.model_history or name in state.upstream_models:
            known[name] = set(state.model_history.get(name, ()))
            known[name].update(item["id"] for item in state.upstream_models.get(name, ()))
    return known


def unknown_higher_priority(state: RuntimeState, upstream: str) -> bool:
    for name in upstream_order(state):
        if name == upstream:
            return False
        if name not in state.model_history and name not in state.upstream_models:
            return True
    return False


def qualified_selection(requested: str, state: RuntimeState) -> tuple[str, str] | None:
    for name in sorted(state.config["upstreams"], key=len, reverse=True):
        prefix = f"{name}/"
        if requested.startswith(prefix) and requested[len(prefix):]:
            return name, requested[len(prefix):]
    return None


def upstream_model_routes(state: RuntimeState) -> dict[str, tuple[str, str]]:
    """Stable discovered ownership; missing data never implies failover."""
    known = known_upstream_models(state)
    routes: dict[str, tuple[str, str]] = {}
    owners: dict[str, list[str]] = {}
    for name in upstream_order(state):
        # Keep the upstream's presentation order, then append retired IDs.
        current = [item["id"] for item in state.upstream_models.get(name, ())]
        model_ids = dict.fromkeys(current + sorted(known.get(name, set()) - set(current)))
        for model_id in model_ids:
            routes.setdefault(model_id, (name, model_id))
            owners.setdefault(model_id, []).append(name)

    reserved = set(routes) | set(state.config.get("models") or {})
    for model_id, providers in owners.items():
        # A partial catalog exposes explicit selectors, not an uncertain bare ID.
        if (
            len(providers) < 2
            and not unknown_higher_priority(state, providers[0])
            and qualified_selection(model_id, state) is None
        ):
            continue
        for name in providers:
            qualified = f"{name}/{model_id}"
            if qualified not in reserved:
                routes[qualified] = (name, model_id)
                reserved.add(qualified)
    # Once exposed, a selector cannot turn into another provider's native ID.
    routes.update(state.selector_bindings)
    return routes


def unique_models(state: RuntimeState) -> list[dict[str, str]]:
    aliases = state.config.get("models") or {}
    result = [model_object(model_id, "model-mapper") for model_id in aliases]
    current = {name: {item["id"] for item in models} for name, models in state.upstream_models.items()}
    for model_id, (upstream, target) in upstream_model_routes(state).items():
        if model_id in aliases or target not in current.get(upstream, set()):
            continue
        if model_id == target and (
            unknown_higher_priority(state, upstream)
            or qualified_selection(model_id, state) is not None
        ):
            continue
        result.append(model_object(model_id, upstream))
    return result


async def refresh_upstream_models(state: RuntimeState) -> None:
    config = state.config
    cache = config.get("model_cache") or {}
    timeout = float(cache.get("request_timeout_seconds", 10))
    refreshed = dict(state.upstream_models)
    async with httpx.AsyncClient(timeout=timeout) as client:
        for upstream_name, upstream in config["upstreams"].items():
            try:
                # Bound the entire discovery call, not only idle socket reads.
                async with asyncio.timeout(timeout):
                    response = await client.get(
                        f"{upstream['base_url'].rstrip('/')}/models",
                        headers={"Authorization": f"Bearer {upstream['api_key']}"},
                    )
                    response.raise_for_status()
                    payload = response.json()
                if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                    raise ValueError("models response must be an object with a data list")
                data = payload["data"]
                if any(
                    not isinstance(item, dict)
                    or not isinstance(item.get("id"), str)
                    or not item["id"].strip()
                    for item in data
                ):
                    raise ValueError("every model must have a nonempty string id")
                refreshed[upstream_name] = [model_object(item["id"], upstream_name) for item in data]
                logger.info(
                    "cached /v1/models %s: %s",
                    upstream_name,
                    ", ".join(item["id"] for item in refreshed[upstream_name]) or "(empty)",
                )
            except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError) as exc:
                logger.warning("upstream %s /v1/models refresh failed: %s", upstream_name, exc)

    history = known_upstream_models(state)
    for name, models in refreshed.items():
        history.setdefault(name, set()).update(item["id"] for item in models)
    # Publish a complete round without an await between these assignments.
    state.model_history = history
    state.upstream_models = refreshed
    for exposed, (name, target) in upstream_model_routes(state).items():
        if exposed != target:
            state.selector_bindings.setdefault(exposed, (name, target))


async def model_cache_loop(state: RuntimeState) -> None:
    try:
        while True:
            await refresh_upstream_models(state)
            state.cache_ready.set()
            interval = float((state.config.get("model_cache") or {}).get("ttl_seconds", 1800))
            try:
                # A retired generation finishes its current refresh for requests
                # already using it, then exits without waiting for the old TTL.
                await asyncio.wait_for(state.retired.wait(), timeout=interval)
            except TimeoutError:
                continue
            return
    finally:
        state.cache_ready.set()


def install_runtime(application: FastAPI, config: dict[str, Any]) -> RuntimeState:
    """Publish config, empty cache and readiness together, without an await."""
    previous = getattr(application.state, "runtime", None)
    state = RuntimeState(config)
    if cache_enabled(config):
        if previous is not None:
            # Auth/TTL edits clear the active cache, but must not erase ownership
            # and cause failover if an unchanged endpoint is temporarily down.
            known = known_upstream_models(previous)
            for name, upstream in config["upstreams"].items():
                old = previous.config["upstreams"].get(name)
                if old is not None and name in known and all(
                    old.get(key) == upstream.get(key) for key in ("base_url", "api_key")
                ):
                    state.model_history[name] = set(known[name])
            state.selector_bindings = {
                exposed: route for exposed, route in previous.selector_bindings.items()
                if route[0] in state.model_history
            }
        task = asyncio.create_task(model_cache_loop(state), name="model-proxy-cache")
        application.state.background_tasks.add(task)

        def finished(done: asyncio.Task[None]) -> None:
            application.state.background_tasks.discard(done)
            if not done.cancelled() and (error := done.exception()) is not None:
                logger.error("model cache task failed", exc_info=(type(error), error, error.__traceback__))

        task.add_done_callback(finished)
    else:
        state.cache_ready.set()
    application.state.runtime = state
    if previous is not None:
        previous.retired.set()
    return state


async def config_watch_loop(application: FastAPI, path: Path, source: bytes) -> None:
    """Debounce content changes, including atomic saves and preserved timestamps."""
    observed = attempted = source
    changed_at = 0.0
    read_failed = False
    loop = asyncio.get_running_loop()
    while True:
        watch = application.state.runtime.config.get("config_watch") or {}
        if not watch.get("enabled", True):
            return
        await asyncio.sleep(float(watch.get("interval_seconds", 1)))
        try:
            current = path.read_bytes()
        except OSError as exc:
            if not read_failed:
                logger.warning("config read failed, keeping the running config: %s", exc)
            read_failed = True
            # A temporary deletion must not count toward the settle period.
            changed_at = loop.time()
            continue
        read_failed = False
        if current != observed:
            observed, changed_at = current, loop.time()
        if current == attempted or loop.time() - changed_at < float(watch.get("settle_seconds", 0.5)):
            continue
        attempted = current
        try:
            reloaded = load_config(path, content=current)
        except (RuntimeError, ValueError, yaml.YAMLError) as exc:
            # Parser exceptions can contain lines with credentials; log only location.
            if isinstance(exc, yaml.MarkedYAMLError):
                mark = exc.problem_mark
                detail = f"invalid YAML at line {mark.line + 1}, column {mark.column + 1}" if mark else "invalid YAML"
            else:
                detail = str(exc)
            logger.error("config reload rejected, keeping the running config: %s", detail)
            continue
        install_runtime(application, reloaded)
        logger.info("config reloaded from %s; model cache refresh restarted", path)


@asynccontextmanager
async def lifespan(application: FastAPI):
    # Importing the module has no configuration or event-loop side effects.
    # Every startup (including another lifespan in the same process) reads anew.
    path = config_path()
    source = path.read_bytes()
    config = load_config(path, content=source)
    logger.setLevel(os.getenv("MODEL_MAPPER_LOG_LEVEL", "INFO").upper())
    application.state.background_tasks = set()
    install_runtime(application, config)
    watcher = None
    try:
        if (config.get("config_watch") or {}).get("enabled", True):
            watcher = asyncio.create_task(config_watch_loop(application, path, source), name="model-proxy-config-watch")
        yield
    finally:
        if watcher is not None:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        tasks = list(application.state.background_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        del application.state.runtime


app = FastAPI(title="Model Mapper", lifespan=lifespan)


async def require_auth(request: Request) -> None:
    state = request.app.state.runtime
    request.state.runtime = state
    expected = (state.config.get("auth") or {}).get("api_key")
    if not expected:
        return
    scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not supplied:
        # Anthropic clients (Claude Code, the Anthropic SDKs) authenticate with x-api-key.
        supplied = request.headers.get("x-api-key", "")
    if not supplied or not secrets.compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(401, "Invalid or missing API key", {"WWW-Authenticate": "Bearer"})


def resolve_model(requested: str, state: RuntimeState) -> tuple[str, str, str]:
    """Resolve exactly one upstream; discovery failures never enable failover."""
    cfg = state.config
    mapping = (cfg.get("models") or {}).get(requested)
    if mapping:
        return mapping["upstream"], mapping["model"], "mapping"
    route = upstream_model_routes(state).get(requested)
    if route is not None:
        upstream, target = route
        if requested != target:
            return upstream, target, "qualified"
        if qualified_selection(requested, state) is not None:
            raise HTTPException(409, "Model ID conflicts with an upstream selector; configure an explicit mapping or qualify its provider")
        if unknown_higher_priority(state, upstream):
            raise HTTPException(503, "Model ownership is uncertain: a higher-priority catalog is unavailable; use an explicit upstream/model")
        if not any(item["id"] == target for item in state.upstream_models.get(upstream, ())):
            status = 404 if upstream in state.upstream_models else 503
            raise HTTPException(status, f"Model is no longer advertised by its upstream {upstream!r}; automatic failover is disabled")
        return upstream, target, "owner"

    # Match configured provider names exactly; preserve slashes in native IDs.
    # Native IDs (including retired ones) were considered above, so selectors
    # cannot silently replace a previously discovered organization/model ID.
    selection = qualified_selection(requested, state)
    if selection is not None:
        return selection[0], selection[1], "qualified"
    if cache_enabled(cfg):
        known = known_upstream_models(state)
        if any(name not in known for name in cfg["upstreams"]):
            raise HTTPException(503, "Model catalogs are incomplete; use an explicit upstream/model")
        raise HTTPException(404, "Unknown model; configure a mapping or use an explicit upstream/model")
    # Turning discovery off explicitly opts bare IDs into default passthrough.
    return cfg["default_upstream"], requested, "default"


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/models", dependencies=[Depends(require_auth)])
async def models(request: Request) -> dict[str, Any]:
    return {"object": "list", "data": unique_models(request.state.runtime)}


ANTHROPIC_DEFAULT_VERSION = "2023-06-01"


def upstream_request_headers(request: Request, upstream: dict[str, Any], style: str) -> dict[str, str]:
    """Headers for the upstream call.

    Both styles send Authorization, which every OpenAI-compatible upstream accepts, so
    an aggregator that speaks both protocols keeps working. The anthropic style adds the
    Messages API headers the client sent: x-api-key is the documented credential and
    anthropic-version pins the protocol revision between client and upstream.
    """
    headers = {
        "Authorization": f"Bearer {upstream['api_key']}",
        "Content-Type": "application/json",
        "Accept-Encoding": request.headers.get("accept-encoding", "identity"),
    }
    user_agent = request.headers.get("user-agent")
    if user_agent is not None:
        headers["User-Agent"] = user_agent
    if style == "anthropic":
        headers["x-api-key"] = upstream["api_key"]
        headers["anthropic-version"] = request.headers.get("anthropic-version", ANTHROPIC_DEFAULT_VERSION)
        beta = request.headers.get("anthropic-beta")
        if beta:
            headers["anthropic-beta"] = beta
    return headers


async def close_upstream(response: httpx.Response | None, client: httpx.AsyncClient) -> None:
    # ASGI disconnect cancellation must not interrupt transport cleanup.
    with anyio.CancelScope(shield=True):
        try:
            if response is not None:
                await response.aclose()
        finally:
            await client.aclose()


class ProxyStreamingResponse(StreamingResponse):
    """Own the upstream even if ASGI fails before the generator's first step."""

    def __init__(self, content: AsyncIterator[bytes], response: httpx.Response, client: httpx.AsyncClient, **kwargs: Any):
        super().__init__(content, **kwargs)
        self.upstream_response = response
        self.upstream_client = client

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    await self.body_iterator.aclose()
            finally:
                await close_upstream(self.upstream_response, self.upstream_client)


def reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


async def proxy_endpoint(request: Request, endpoint: str, style: str = "openai"):
    try:
        body = json.loads(await request.body(), parse_constant=reject_json_constant)
        if not isinstance(body, dict):
            raise ValueError("Expected an object")
        # Also reject numeric overflow such as 1e999, which json.loads makes inf.
        json.dumps(body, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, "Request body must be a valid JSON object") from exc
    requested = body.get("model")
    if not isinstance(requested, str) or not requested.strip():
        raise HTTPException(400, "Request must include a model")
    if "stream" in body and not isinstance(body["stream"], bool):
        raise HTTPException(400, "stream must be a boolean")
    # Authentication, routing and cache readiness use one config generation.
    state = request.state.runtime
    cfg = state.config
    if cache_enabled(cfg) and requested not in (cfg.get("models") or {}):
        await state.cache_ready.wait()
    upstream_name, target, route = resolve_model(requested, state)
    if route == "default":
        logger.info("discovery disabled; model %s explicitly uses default upstream %s", requested, upstream_name)
    upstream = cfg["upstreams"][upstream_name]
    payload = dict(body, model=target)
    streaming = payload.get("stream", False)
    label = f"{request.method} {request.url.path} model={requested} -> {upstream_name}/{target}"
    logger.info("%s stream=%s route=%s", label, streaming, route)
    client = httpx.AsyncClient(timeout=upstream.get("timeout", 120.0))
    response = None
    handed_off = False
    try:
        response = await client.send(
            client.build_request(
                "POST",
                f"{upstream['base_url'].rstrip('/')}/{endpoint}",
                headers=upstream_request_headers(request, upstream, style),
                json=payload,
            ),
            stream=True,
        )
        headers = {}
        for name in ("content-encoding", "retry-after", "x-request-id", "request-id"):
            if name in response.headers:
                headers[name] = response.headers[name]
        media_type = response.headers.get("content-type", "application/json")
        status = response.status_code

        if not streaming:
            content = b"".join([chunk async for chunk in response.aiter_raw()])
            if status >= 400:
                logger.warning("%s status=%s body=%s", label, status, body_snippet(content, encoding=headers.get("content-encoding")))
            return Response(content=content, status_code=status, media_type=media_type, headers=headers)

        if status >= 400:
            logger.warning("%s status=%s (streamed upstream error)", label, status)

        async def body_stream() -> AsyncIterator[bytes]:
            sent = 0
            try:
                async for chunk in response.aiter_raw():
                    sent += len(chunk)
                    yield chunk
            except httpx.HTTPError as exc:
                logger.error("%s upstream stream failed after bytes=%d: %s", label, sent, exc)
                raise

        result = ProxyStreamingResponse(body_stream(), response, client, status_code=status, media_type=media_type, headers=headers)
        handed_off = True
        return result
    except httpx.TimeoutException as exc:
        logger.error("%s upstream timed out: %s", label, exc)
        raise HTTPException(504, f"Upstream {upstream_name!r} timed out") from exc
    except httpx.HTTPError as exc:
        logger.error("%s upstream request failed: %s", label, exc)
        raise HTTPException(502, f"Upstream {upstream_name!r} request failed") from exc
    finally:
        if not handed_off:
            await close_upstream(response, client)


@app.post("/v1/chat/completions", dependencies=[Depends(require_auth)])
async def chat_completions(request: Request):
    return await proxy_endpoint(request, "chat/completions")


@app.post("/v1/responses", dependencies=[Depends(require_auth)])
async def responses(request: Request):
    return await proxy_endpoint(request, "responses")


@app.post("/v1/messages", dependencies=[Depends(require_auth)])
async def messages(request: Request):
    """Anthropic Messages API passthrough, for Claude Code and the Anthropic SDKs."""
    return await proxy_endpoint(request, "messages", style="anthropic")


@app.post("/v1/messages/count_tokens", dependencies=[Depends(require_auth)])
async def messages_count_tokens(request: Request):
    return await proxy_endpoint(request, "messages/count_tokens", style="anthropic")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("MODEL_MAPPER_HOST", "127.0.0.1"),
        port=int(os.getenv("MODEL_MAPPER_PORT", "15731")),
    )
