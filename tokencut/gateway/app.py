"""TokenCut gateway (Iteration 2).

Sits between a coding agent and its model provider. Each request is split into
segments and measured, forwarded, and the response is streamed straight back while the
provider's billed usage is read from it. Two modes (TOKENCUT_MODE):
    shadow (default)  forward unchanged; report what trimming would save
    trim              send the cache-safe trimmed request (see trimmer.py); fail open

Point an agent at it:
    Claude Code:  ANTHROPIC_BASE_URL=http://127.0.0.1:8787/anthropic
    OpenAI SDKs:  base_url = http://127.0.0.1:8787/openai/v1
    Gemini:       base URL  http://127.0.0.1:8787/gemini
"""

import asyncio
import hmac
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import httpx2
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from tokencut.contracts import Tier
from tokencut.gateway import panel
from tokencut.gateway.beforeafter import MAX_CHARS, InspectStore, diff_bodies, media_list
from tokencut.gateway.history import CacheEventConfig
from tokencut.gateway.inline import CombinedUsage, InlineRetrieve
from tokencut.gateway.ode import (
    Chooser,
    ModelNameRestorer,
    OdeConfig,
    apply_arm,
    arm_settings,
    task_numbers,
)
from tokencut.gateway.ode import (
    choose as choose_arm,
)
from tokencut.gateway.records import RequestLog, analyse, now_iso
from tokencut.gateway.routing import (
    RouteConfig,
    claude_litellm_headers,
    claude_via_litellm,
    gpt_headers,
    model_from_body,
    move_tool_documents,
    pick_route,
)
from tokencut.gateway.session import SessionStore
from tokencut.gateway.task_router import load_router
from tokencut.gateway.trimmer import TrimConfig
from tokencut.gateway.usage import UsageSniffer
from tokencut.gateway.virtual import VirtualConfig

log = logging.getLogger("tokencut.gateway")
_LIVE_PAGE = Path(__file__).with_name("live.html")

DEFAULT_UPSTREAMS = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com",
    "gemini": "https://generativelanguage.googleapis.com",
}
# Requests we measure; every other path (model lists, token counting, ...) is only forwarded.
_INFERENCE_PATHS = {
    "anthropic": re.compile(r"(^|/)v1/messages$"),
    "openai": re.compile(r"(^|/)chat/completions$"),
    "gemini": re.compile(r"models/[^/:]+:(generateContent|streamGenerateContent)$"),
}
# Hop-by-hop / transport headers that must not be copied between the two connections.
# accept-encoding is dropped so the provider answers uncompressed and usage can be read.
_DROP_REQUEST_HEADERS = {
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "te",
    "upgrade",
    "proxy-authorization",
    "proxy-connection",
    "accept-encoding",
    "x-tokencut-key",  # the local client key never leaves the gateway
}
_DROP_RESPONSE_HEADERS = {"content-length", "connection", "keep-alive", "transfer-encoding"}
_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"]


@dataclass
class GatewayConfig:
    upstreams: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_UPSTREAMS))
    log_dir: Path | None = Path("logs/gateway")
    capture: bool = False  # save full request bodies (local only) for test fixtures
    inspect: bool = False  # keep the newest request bodies in RAM for the panel's before / after tab
    mode: str = "shadow"  # "shadow": forward unchanged, report possible savings; "trim": apply
    trim: TrimConfig = field(default_factory=TrimConfig)
    cache_events: bool = True  # re-trim history when the provider cache is lost anyway
    events: CacheEventConfig = field(default_factory=CacheEventConfig)
    virtual: VirtualConfig = field(default_factory=VirtualConfig)  # CCR, lazy tool loading
    route: RouteConfig = field(default_factory=RouteConfig)  # dual-plan demo (GPT via LiteLLM)
    router_dir: str | None = None  # prompt router model folder (TOKENCUT_ROUTER_DIR)
    router_repo: str | None = None  # else this public Hugging Face repo (TOKENCUT_ROUTER_REPO)
    router: object | None = None  # loaded router (tests pass a fake)
    client_key: str | None = None  # TOKENCUT_KEY: proxy requests must send it in x-tokencut-key
    ode: OdeConfig = field(default_factory=OdeConfig)  # TOKENCUT_ODE*: model x trim per request

    # [#2] SETTINGS FROM ENVIRONMENT VARIABLES
    #   What: turns every TOKENCUT_* variable (table in CLAUDE.md section 3) into one
    #         GatewayConfig object. Nothing else in the gateway reads os.environ for these.
    #   Groups it builds:
    #     - upstreams      where each provider really lives (api.anthropic.com, ...)
    #     - mode           "shadow" (measure only) or "trim" (really send the smaller request)
    #     - TrimConfig     on-arrival trimming [#15]: tier, min size, images, PDFs, note, briefs
    #     - CacheEventConfig  history re-trim at cache events [#22], R10 task masking [#26],
    #                      tool pruning [#25]
    #     - VirtualConfig  CCR (tokencut_retrieve) and lazy tools [#30]
    #     - RouteConfig    GPT / Claude through LiteLLM [#34]
    #     - OdeConfig      model choice per task [#60]
    #   Why: one place to read settings = easy to test (tests build GatewayConfig directly).
    #   A wrong TOKENCUT_MODE raises here, so a typo is seen at start, not mid-session.
    @classmethod
    def from_env(cls) -> "GatewayConfig":
        upstreams = {
            name: os.environ.get(f"TOKENCUT_{name.upper()}_UPSTREAM", url).rstrip("/")
            for name, url in DEFAULT_UPSTREAMS.items()
        }
        log_dir = os.environ.get("TOKENCUT_LOG_DIR", "logs/gateway")
        mode = os.environ.get("TOKENCUT_MODE", "shadow")
        if mode not in ("shadow", "trim"):
            raise ValueError(f"TOKENCUT_MODE must be 'shadow' or 'trim', not {mode!r}")
        trim = TrimConfig(
            tier=Tier(os.environ.get("TOKENCUT_TIER", TrimConfig.tier.value)),
            min_tokens=int(os.environ.get("TOKENCUT_MIN_TRIM_TOKENS", TrimConfig.min_tokens)),
            resize_images=os.environ.get("TOKENCUT_RESIZE_IMAGES", "1") != "0",
            trim_borders=os.environ.get("TOKENCUT_TRIM_BORDERS", "1") != "0",
            media_user=os.environ.get("TOKENCUT_MEDIA_USER", "") == "1",
            pdf_text_pages=os.environ.get("TOKENCUT_PDF_TEXT_PAGES", "1") != "0",
            system_note=os.environ.get("TOKENCUT_SYSTEM_NOTE", "") == "1",
            prompt_brief=os.environ.get("TOKENCUT_PROMPT_BRIEF", "") == "1",
            brief_threshold=float(os.environ.get("TOKENCUT_BRIEF_THRESHOLD",
                                                 TrimConfig.brief_threshold)),
        )
        events = CacheEventConfig(
            cache_ttl_seconds=int(os.environ.get("TOKENCUT_CACHE_TTL",
                                                 CacheEventConfig.cache_ttl_seconds)),
            gpt_cache_ttl_seconds=int(os.environ.get("TOKENCUT_GPT_CACHE_TTL",
                                                     CacheEventConfig.gpt_cache_ttl_seconds)),
            prune_tools=os.environ.get("TOKENCUT_PRUNE_TOOLS", "") == "1",
            task_masking=os.environ.get("TOKENCUT_TASK_MASK", "1") != "0",
            task_mask_min_tokens=int(os.environ.get("TOKENCUT_TASK_MASK_TOKENS",
                                                    CacheEventConfig.task_mask_min_tokens)),
        )
        core = os.environ.get("TOKENCUT_CORE_TOOLS")
        if core:
            events.core_tools = tuple(t.strip() for t in core.split(",") if t.strip())
        virtual = VirtualConfig(
            ccr=os.environ.get("TOKENCUT_CCR", "") == "1",
            lazy_tools=os.environ.get("TOKENCUT_LAZY_TOOLS", "") == "1",
            core_tools=events.core_tools,
        )
        return cls(
            upstreams=upstreams,
            log_dir=Path(log_dir) if log_dir else None,
            capture=os.environ.get("TOKENCUT_CAPTURE", "") == "1",
            inspect=os.environ.get("TOKENCUT_INSPECT", "") == "1",
            mode=mode,
            trim=trim,
            cache_events=os.environ.get("TOKENCUT_CACHE_EVENTS", "1") != "0",
            events=events,
            virtual=virtual,
            route=RouteConfig.from_env(),
            router_dir=os.environ.get("TOKENCUT_ROUTER_DIR") or None,
            router_repo=os.environ.get("TOKENCUT_ROUTER_REPO") or None,
            client_key=os.environ.get("TOKENCUT_KEY") or None,
            ode=OdeConfig.from_env(),
        )


def create_app(
    config: GatewayConfig | None = None, transport: httpx2.AsyncBaseTransport | None = None
) -> FastAPI:
    # [#3] BUILD THE APP (runs once, at gateway start)
    #   1. config from env [#2] (tests pass their own config + a fake `transport` = fake provider)
    #   2. RequestLog [#39]: numbers-only JSONL logs + totals for /tokencut/stats and the panel
    #   3. SessionStore [#21]: per-conversation memory in RAM, needed for cache events [#22]
    #   4. prompt router (ONNX model, [#31a]) only if task briefs or ODE need it; None = feature
    #      off (fail open: a missing model never stops the gateway)
    #   5. ODE Chooser [#60] only in shadow / on mode, and only if the router loaded
    #   6. one shared httpx2 client for all upstream calls (long read timeout: model replies
    #      can stream for minutes)
    #   7. web routes: /tokencut/* (health, stats, panel [#4]) and /{provider}/{path} -> forward [#5]
    config = config or GatewayConfig.from_env()
    request_log = RequestLog(config.log_dir, config.capture)
    if config.inspect:
        request_log.inspect = InspectStore()  # RAM only, never written to disk
    # Conversation memory for cache-event trimming (in shadow mode its decisions are never sent).
    session = (SessionStore(), config.events) if config.cache_events else None
    # Once, at start. None = no briefs and no ODE task numbers (both fail open).
    if (config.trim.prompt_brief or config.ode.on) and config.router is None:
        config.router = load_router(config.router_dir, config.router_repo)
    # ODE choosing (shadow / on) needs the prior and the router; without either it stays off
    # and requests go out unchanged (fail open).
    chooser = None
    if config.ode.chooses:
        if config.router is None:
            log.warning("ODE %s: no prompt router, so ODE does not choose", config.ode.mode)
        else:
            try:
                chooser = Chooser.load(config.ode, gpt_route=bool(config.route.gpt_upstream))
            except Exception:
                log.warning("ODE %s: could not load the prior, so ODE does not choose",
                            config.ode.mode, exc_info=True)
    started_at = time.time()
    timeout = httpx2.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = httpx2.AsyncClient(timeout=timeout, transport=transport)
        yield
        await app.state.client.aclose()

    app = FastAPI(title="TokenCut gateway", version="0.2.0", lifespan=lifespan)
    app.state.request_log = request_log

    # [#4] TOKENCUT'S OWN PAGES (not forwarded to any provider)
    #   /tokencut/health   which features are on (launch.py waits for this at start [#72])
    #   /tokencut/stats    totals over recent requests: tokens by kind, saved_by method, cache
    #                      events, billed usage (RequestLog.summary, [#39])
    #   /tokencut/recent   newest requests, numbers only (the live panel's feed)
    #   /tokencut/system   machine / settings info for the panel
    #   /tokencut/inspect  "Before and after" view (only with TOKENCUT_INSPECT=1, RAM only)
    #   /tokencut/         the live panel page (live.html)
    @app.get("/tokencut/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "mode": config.mode,
            "tier": config.trim.tier.value,
            "cache_events": config.cache_events,
            "prune_tools": config.events.prune_tools,
            "task_masking": config.events.task_masking,
            "ccr": config.virtual.ccr,
            "lazy_tools": config.virtual.lazy_tools,
            "gpt_upstream": config.route.gpt_upstream,
            "ode": config.ode.mode,
            "ode_force_arm": config.ode.force_arm,
            "ode_choosing": chooser is not None,
            "ode_arms": list(chooser.arms) if chooser is not None else [],
        }

    @app.get("/tokencut/stats")
    async def stats() -> dict:
        summary = request_log.summary()
        summary["totals"] = {"since_start": request_log.since_start.as_dict(),
                             "all_time": request_log.all_time.as_dict()}
        if chooser is not None:
            summary["ode_choices"] = chooser.summary()
        return summary

    @app.get("/tokencut/recent")
    async def recent(limit: int = 40) -> list[dict]:
        return request_log.recent_feed(max(1, min(limit, 500)))

    @app.get("/tokencut/system")
    async def system() -> dict:
        # Checks touch files and the connector's port: keep them off the event loop.
        return await asyncio.to_thread(panel.system_info, config, chooser, started_at)

    @app.get("/tokencut/inspect/{rid}")
    async def inspect_request(rid: str, full: bool = False) -> JSONResponse:
        pair = request_log.inspect.get(rid) if request_log.inspect is not None else None
        if pair is None:
            return JSONResponse(status_code=404, content={"error": "not kept (TOKENCUT_INSPECT=1 "
                                                                   "keeps the newest requests)"})
        try:
            result = await asyncio.to_thread(
                lambda: {"id": rid, **diff_bodies(
                    json.loads(pair[0]), json.loads(pair[1]),
                    10_000_000 if full else MAX_CHARS)})
        except ValueError:
            return JSONResponse(status_code=422, content={"error": "request body is not JSON"})
        return JSONResponse(result)

    @app.get("/tokencut/inspect/{rid}/media/{side}/{number}")
    async def inspect_media(rid: str, side: str, number: int) -> Response:
        pair = request_log.inspect.get(rid) if request_log.inspect is not None else None
        if pair is None or side not in ("before", "after") or number < 0:
            return Response(status_code=404)
        try:
            found = media_list(json.loads(pair[0 if side == "before" else 1]))
        except ValueError:
            return Response(status_code=404)
        if number >= len(found):
            return Response(status_code=404)
        mime, raw = found[number]
        return Response(content=raw, media_type=mime or "application/octet-stream")

    @app.get("/tokencut/", response_class=HTMLResponse)
    async def live_page() -> str:
        return _LIVE_PAGE.read_text(encoding="utf-8")

    # [#5] FORWARD: EVERY AGENT REQUEST STARTS HERE  (the heart of the live gateway)
    #   Called for any URL /anthropic/..., /openai/..., /gemini/... (routes added at the end of
    #   create_app). `provider` = which API format the body is in; `path` = rest of the URL.
    #   The journey of one request (each step has its own [#N] comment below):
    #     [#5]  key check, read body, start the numbers-only `record` for the log
    #     [#6]  only real model calls (POST /v1/messages ...) are analysed / trimmed
    #     [#7]  ODE chooses an arm (model x trim level) at a new task   (shadow / on)
    #     [#8]  ODE swaps the model in the body                          (force / on)
    #     [#9]  trim mode: analyse + trim BEFORE sending; shadow: measure in parallel
    #     [#34] pick the route (direct to provider, or via LiteLLM)
    #     [#35] send upstream (fallback: LiteLLM down -> straight to Anthropic)
    #     [#36] read billed usage from the reply bytes while they stream back
    #     [#37] optional: answer tokencut_retrieve inside the reply stream (CCR)
    #     [#38] stream the reply to the agent unchanged
    #     [#39] write the log line (numbers only)
    #   Golden rule ("fail open"): any error in TokenCut's own work -> send the ORIGINAL
    #   request. The agent must never break because of TokenCut.
    async def forward(provider: str, path: str, request: Request) -> Response:
        # [#5] Key check: with TOKENCUT_KEY set, only programs started by `tokencut` (which
        # add the x-tokencut-key header, see userconfig.agent_env [#73]) may use the gateway.
        # compare_digest = constant-time compare (no timing leak of the key).
        if config.client_key and not hmac.compare_digest(
            request.headers.get("x-tokencut-key", "").encode(), config.client_key.encode()
        ):
            # Only local programs given the key may use the gateway (and the user's logins).
            return JSONResponse(status_code=401, content={"type": "error", "error": {
                "type": "authentication_error",
                "message": "TokenCut: missing or wrong x-tokencut-key (start the agent with "
                           "`tokencut`)"}})
        started = time.perf_counter()
        body = await request.body()  # raw JSON bytes exactly as the agent sent them
        original = body  # the agent's request, before ODE / trimming change it
        # `record` = one log line. ONLY numbers / labels go in (privacy rule): never prompt
        # text, code, headers or keys. "auth" only says WHICH kind of login was used.
        record: dict = {
            "ts": now_iso(),
            "provider": provider,
            "method": request.method,
            "path": path,
            "auth": ("bearer" if request.headers.get("authorization")
                     else "api_key" if request.headers.get("x-api-key") else None),
            "analysis": None,
            "id": uuid.uuid4().hex[:10],
        }

        analysis_task = None
        send_body = body
        applied = None  # what ODE did to this request (None: not an ODE request)
        req_virtual = config.virtual  # this request's CCR / lazy-tools settings (an arm may change them)
        # [#6] IS THIS A MODEL CALL?  Only POST to the inference path (Anthropic v1/messages,
        # OpenAI chat/completions, Gemini generateContent) is analysed and trimmed. Everything
        # else (model lists, token counting, ...) skips straight to sending [#34].
        if request.method == "POST" and _INFERENCE_PATHS[provider].search(path):
            request_log.save_capture(provider, body)  # only with TOKENCUT_CAPTURE=1 (local)
            # events / virtual start as the gateway-wide settings; an ODE arm may change
            # them for this one request [#8].
            events, virtual = config.events, config.virtual
            req_virtual = virtual
            name, choice, chose_numbers = None, None, None
            # [#7] ODE CHOOSES (TOKENCUT_ODE=shadow or on). choose_arm = gateway/ode.py choose()
            # [#61]: if this request starts a new typed task, compute the 13 task numbers and
            # ask the bandit [#63]; otherwise keep the conversation's current arm.
            # asyncio.to_thread: the router model is CPU work, so it runs in a worker thread
            # and does not block other requests.
            if chooser is not None:
                # shadow / on: ODE picks at a new typed task, else keeps the task's arm.
                try:
                    name, choice, chose_numbers = await asyncio.to_thread(
                        choose_arm, provider, body, chooser, config.router)
                except Exception as exc:
                    log.warning("ODE could not choose; forwarding original", exc_info=True)
                    record["ode"] = {"mode": config.ode.mode, "error": type(exc).__name__}
                if choice is not None:
                    record["ode"] = {"mode": config.ode.mode, "choice": choice}
                    if chose_numbers is not None:
                        record["ode"]["task_numbers"] = chose_numbers
            # [#8] ODE APPLIES THE ARM. force = always the TOKENCUT_ODE_FORCE_ARM (practice runs);
            # on = the arm chosen in [#7]. (shadow only logs the choice, never changes the body.)
            # apply_arm [#65] rewrites the "model" field; arm_settings turns the arm's trim
            # level into this request's settings (aggressive = CCR + lazy tools + tool pruning).
            if config.ode.mode == "force" or (config.ode.mode == "on" and name is not None):
                # Swap the model before trimming and routing, so the cache-event memory sees
                # the real model and a GPT arm takes the LiteLLM route. Fail open.
                try:
                    swapped, applied = apply_arm(provider, body, config.ode, config.route, name)
                    if swapped is not None:
                        body = send_body = swapped
                except Exception as exc:
                    log.warning("ODE could not apply the arm; forwarding original", exc_info=True)
                    record["ode"] = {"error": type(exc).__name__}
                if applied is not None and config.ode.mode == "on":
                    record["ode"].update(applied.log())
                    if not applied.skipped:
                        events, virtual = arm_settings(applied.arm, events, virtual)
                elif applied is not None:
                    record["ode"] = applied.log()
                    if not applied.skipped:
                        events, virtual = arm_settings(applied.arm, events, virtual)
                    try:
                        numbers = await asyncio.to_thread(
                            task_numbers, body, config.router)  # ODE's own threshold
                        if numbers is not None:
                            record["ode"]["task_numbers"] = numbers
                    except Exception as exc:
                        log.warning("ODE task numbers failed", exc_info=True)
                        record["ode"]["task_numbers_error"] = type(exc).__name__
            req_virtual = virtual  # after the arm's settings
            req_session = (session[0], events) if session is not None else None
            # [#9] TRIM OR SHADOW.  Both call records.analyse() [#10] with the same inputs.
            #   trim:   wait for analyse, then send the trimmed bytes (`trimmed`) if any.
            #           Adds the trimming time to latency (~85 ms measured on a 4-file request).
            #   shadow: send the ORIGINAL at once; analyse runs in parallel and only its
            #           numbers ("could have saved X") are logged in _finish [#39].
            if config.mode == "trim":
                # Trim before sending. Any failure: send the original request (fail open).
                try:
                    analysis, trimmed = await asyncio.to_thread(
                        analyse, provider, path, body, config.trim, req_session, None, virtual,
                        config.router
                    )
                    record["analysis"] = analysis
                    if trimmed is not None:
                        send_body = trimmed
                        record["trim_applied"] = True
                except Exception as exc:
                    log.warning("trimming failed; forwarding original", exc_info=True)
                    record["analysis_error"] = f"{type(exc).__name__}: {exc}"[:300]
            else:
                # Shadow: measure (and work out the possible trim) in a worker thread while the
                # unchanged request is already on its way, so no latency is added.
                analysis_task = asyncio.create_task(
                    asyncio.to_thread(
                        analyse, provider, path, body, config.trim, req_session, None, virtual,
                        config.router
                    )
                )

        # [#34] ROUTING: WHERE DOES THIS REQUEST GO?
        #   Copy the agent's headers (minus transport headers and our own x-tokencut-key).
        #   pick_route (routing.py) looks at the (possibly ODE-swapped) model name:
        #     "gpt"    -> LiteLLM, which translates to OpenAI for the ChatGPT login; the Claude
        #                 login headers are removed so they never reach OpenAI
        #     "claude" -> LiteLLM too when TOKENCUT_CLAUDE_VIA_LITELLM=1 (the installed default),
        #                 else straight to Anthropic
        #     other providers (openai / gemini paths) -> their own upstream URL
        #   Trimming already happened [#9], so both routes get the same trimmed body.
        headers = {
            k: v for k, v in request.headers.items() if k.lower() not in _DROP_REQUEST_HEADERS
        }
        route = pick_route(provider, model_from_body(body), config.route)
        record["route"] = route
        query = f"?{request.url.query}" if request.url.query else ""
        direct_url = f"{config.upstreams[provider]}/{path}{query}"
        direct_headers = headers
        is_inference = _INFERENCE_PATHS[provider].search(path) is not None
        if route == "gpt":
            # Same Anthropic-format body; LiteLLM translates it for the ChatGPT plan.
            url = f"{config.route.gpt_upstream}/{path}{query}"
            headers = gpt_headers(headers, config.route)
            record["via"] = "litellm"
            if is_inference:
                # ChatGPT rejects PDFs inside tool results: move them next to the tool result
                # (in shadow mode too, or the request fails). Fail open: send as it was.
                try:
                    moved_body, moved = move_tool_documents(json.loads(send_body))
                    if moved:
                        send_body = json.dumps(moved_body, ensure_ascii=False,
                                               separators=(",", ":")).encode()
                        record["gpt_documents_moved"] = moved
                except (ValueError, TypeError, AttributeError):
                    log.warning("could not move tool documents for the GPT route", exc_info=True)
        elif route == "claude" and is_inference and claude_via_litellm(config.route):
            # LiteLLM forwards the Claude plan login to Anthropic; direct send is the fallback.
            url = f"{config.route.gpt_upstream}/{path}{query}"
            headers = claude_litellm_headers(headers, config.route)
            record["via"] = "litellm"
        else:
            url = direct_url
            if route in ("claude", "gpt"):
                record["via"] = "direct"
        if request_log.inspect is not None and is_inference and request.method == "POST":
            request_log.inspect.add(record["id"], original, send_body)
        # Ask for an uncompressed reply, or usage can't be read (the client's default is gzip).
        headers["accept-encoding"] = "identity"
        client: httpx2.AsyncClient = app.state.client
        # [#35] SEND UPSTREAM. stream=True: we get the reply headers at once and read the body
        # chunk by chunk, so the agent sees the model's tokens as fast as without TokenCut.
        #   LiteLLM not reachable on the Claude route -> retry straight to Anthropic (fail open).
        #   Provider not reachable at all -> 502 error in the provider's error format.
        try:
            try:
                upstream = await client.send(
                    client.build_request(request.method, url, headers=headers, content=send_body),
                    stream=True,
                )
            except httpx2.RequestError:
                if not (route == "claude" and record.get("via") == "litellm"):
                    raise
                # LiteLLM down: send the Claude request straight to Anthropic (fail open).
                log.warning("LiteLLM unreachable; sending Claude request directly")
                record.update(via="direct", fallback="litellm_unreachable")
                upstream = await client.send(
                    client.build_request(
                        request.method, direct_url, headers=direct_headers, content=send_body
                    ),
                    stream=True,
                )
        except httpx2.RequestError as exc:
            record.update(status=502, error=f"upstream unreachable: {type(exc).__name__}")
            await _finish(record, analysis_task, None, started, request_log)
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "type": "tokencut_upstream_error",
                        "message": f"TokenCut could not reach {provider}: {exc}",
                    }
                },
            )

        record["status"] = upstream.status_code
        # [#36] USAGE SNIFFER (usage.py): reads the provider's own billed numbers (input, cache
        # read, cache write, output tokens) from the reply bytes as they pass. These are the
        # REAL money numbers (our tiktoken counts are only an estimate, ~1.5x low for Claude).
        sniffer = UsageSniffer(
            provider,
            upstream.headers.get("content-type", ""),
            upstream.headers.get("content-encoding", ""),
        )

        restorer = None
        if (applied is not None and config.ode.restore_model and applied.sent != applied.requested
                and upstream.status_code == 200):
            restorer = ModelNameRestorer(applied.sent, applied.requested, sniffer.streaming)

        # [#37] INLINE RETRIEVE (only with CCR on, inline.py): if the model calls
        # tokencut_retrieve in its reply, the gateway answers it itself and asks the model to
        # continue (send_more), all inside the same reply stream, so the agent never sees an
        # "unknown tool" error. Usage of all rounds is added up (CombinedUsage).
        inline = None
        usage_source = sniffer
        if (provider == "anthropic" and upstream.status_code == 200 and sniffer.streaming
                and req_virtual.ccr):
            # tokencut_retrieve answered in the reply stream (inline.py): no "unknown tool"
            # error in the agent. The continuation goes where this request went.
            async def send_more(extra: list[dict]):
                try:
                    data = json.loads(send_body)
                    data["messages"] = [*data["messages"], *extra]
                    follow = await client.send(client.build_request(
                        request.method, url, headers=headers,
                        content=json.dumps(data, ensure_ascii=False,
                                           separators=(",", ":")).encode()), stream=True)
                except (httpx2.RequestError, ValueError, KeyError, TypeError):
                    log.warning("inline retrieve: continuation failed", exc_info=True)
                    return None
                if follow.status_code != 200:
                    await follow.aclose()
                    return None
                return follow

            usage_source = CombinedUsage()
            inline = InlineRetrieve(req_virtual.store, send_more, usage_source)

        async def upstream_chunks():
            if inline is None:
                async for chunk in upstream.aiter_raw():
                    sniffer.feed(chunk)  # usage is read from the provider's own bytes
                    yield chunk
            else:
                async for chunk in inline.stream(upstream):
                    yield chunk
                if inline.answered:
                    record["inline_retrievals"] = inline.answered

        # [#38] RELAY: pass every reply chunk to the agent as it arrives (the reply is never
        # trimmed or changed, except: ModelNameRestorer [#68] may write back the model name the
        # agent asked for). `finally` always closes the upstream and writes the log [#39], even
        # if the agent disconnects halfway.
        async def relay():
            try:
                async for chunk in upstream_chunks():
                    out = restorer.feed(chunk) if restorer is not None else chunk
                    if out:
                        yield out
                if restorer is not None:
                    tail = restorer.close()
                    if tail:
                        yield tail
            finally:
                if restorer is not None and isinstance(record.get("ode"), dict):
                    record["ode"]["model_restored"] = restorer.restored
                await upstream.aclose()
                await _finish(record, analysis_task, usage_source, started, request_log)

        response_headers = {
            k: v for k, v in upstream.headers.items() if k.lower() not in _DROP_RESPONSE_HEADERS
        }
        return StreamingResponse(
            relay(), status_code=upstream.status_code, headers=response_headers
        )

    for provider in DEFAULT_UPSTREAMS:

        async def route(path: str, request: Request, provider: str = provider) -> Response:
            return await forward(provider, path, request)

        app.add_api_route(
            f"/{provider}/{{path:path}}", route, methods=_METHODS, include_in_schema=False
        )
    return app


async def _finish(
    record: dict,
    analysis_task,
    sniffer: UsageSniffer | None,
    started: float,
    request_log: RequestLog,
) -> None:
    """Complete and store the record. Never raises: measuring must not break forwarding."""
    # [#39] FINISH THE LOG LINE: latency, the analysis (in shadow mode: wait for the parallel
    # analyse task now), billed usage from the sniffer [#36]; then RequestLog.add writes one
    # JSON line to logs/gateway/requests-<date>.jsonl and updates the panel totals.
    try:
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if analysis_task is not None:
            try:
                record["analysis"], _ = await analysis_task
            except Exception as exc:  # bad JSON, unexpected shape: forwarded anyway
                log.warning("could not analyse %s request", record["provider"], exc_info=True)
                record["analysis_error"] = f"{type(exc).__name__}: {exc}"[:300]
        usage = sniffer.close() if sniffer is not None else None
        record["usage"] = usage.as_dict() if usage is not None else None
        request_log.add(record)
    except Exception:
        log.exception("could not record request")
