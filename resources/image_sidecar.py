#!/usr/bin/env python3
"""Basalt image-generation sidecar (plan B).

Runs inside the ComfyUI venv (aiohttp available). It owns two things the Rust
layer should not hard-code:

  1. The FLUX 3 Image Klein workflow (t2i + optional Qwen3.5 Chinese expand).
  2. A WebSocket listener on ComfyUI /ws that captures REAL per-step progress
     (`progress` / `progress_state` events) — never parses console text or
     guesses from sparse file sizes.

It exposes a small HTTP API that the Rust layer polls at high frequency and
forwards to the frontend via a Tauri Channel:

  GET  /healthz        -> liveness + comfyui reachability + active job
  POST /generate       -> start a job, returns {jobId}
  GET  /job/{job_id}   -> job state (phase, progress, step, totalSteps, ...)
  GET  /jobs           -> recent jobs
  POST /cancel         -> interrupt the running ComfyUI prompt

All JSON fields are camelCase on purpose (matches the Rust/frontend contract).

Models are data-driven from image_models.json: adding a model needs only a new
catalog entry (plus a family builder if it uses a new node topology).
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

try:
    from aiohttp import web, ClientSession, WSMsgType, ClientError, ClientTimeout
except ImportError as exc:  # pragma: no cover - depends on runtime env
    print(f"[image-sidecar] aiohttp required: {exc}", flush=True)
    sys.exit(2)

# ---------------------------------------------------------------------------
# Legacy FLUX 3 constants — kept only as fallback when the catalog is missing.
# ---------------------------------------------------------------------------
FLUX3_UNET = "flux3-image-klein-nvfp4.safetensors"
FLUX3_CLIP = "qwen3vl_4b_int8_convrot.safetensors"
FLUX3_UPSAMPLER = "qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors"
FLUX3_VAE = "flux2-vae.safetensors"

# ---------------------------------------------------------------------------
# Model catalog (config-driven; loaded from image_models.json at startup)
# ---------------------------------------------------------------------------
FALLBACK_CATALOG: dict[str, Any] = {
    "version": 1,
    "models": [{
        "id": "flux3-klein", "name": "FLUX 3 Image Klein", "shortName": "FLUX 3",
        "description": "NVFP4 快速出图，16 步",
        "family": "flux3",
        "defaults": {"steps": 16, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"},
        "components": {"unet": FLUX3_UNET, "clip": FLUX3_CLIP,
                       "clipType": "flux3", "vae": FLUX3_VAE},
        "latentNode": "EmptyFlux2LatentImage",
        "supportsExpand": True, "upsampler": FLUX3_UPSAMPLER,
        "defaultNegative": "",
    }],
}


def load_catalog(path: str) -> dict[str, Any]:
    if path:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("models"), list) and data["models"]:
                log(f"model catalog loaded: {len(data['models'])} model(s) from {path}")
                return data
            log(f"model catalog invalid at {path}, using fallback")
        except (OSError, ValueError) as exc:
            log(f"model catalog read failed: {exc}, using fallback")
    return copy.deepcopy(FALLBACK_CATALOG)


def find_model(catalog: dict[str, Any], model_id: str) -> tuple[str, dict[str, Any]]:
    models = catalog.get("models", [])
    if not model_id:
        model_id = (models[0].get("id") if models else "flux3-klein")
    for m in models:
        if m.get("id") == model_id:
            return model_id, m
    known = ", ".join(m.get("id", "") for m in models)
    raise ValueError(f"未知模型 {model_id!r}；可选：{known}")


CATALOG: dict[str, Any] = copy.deepcopy(FALLBACK_CATALOG)

FALLBACK_SYSTEM = (
    "You are the prompt upsampler of a text-to-image model. Expand the user's "
    "short request into ONE detailed, self-contained English caption: the exact "
    "text the image model receives. Output only the caption, no explanations, "
    "Markdown, JSON or quotes. Keep every explicit subject, attribute, count "
    "and spatial constraint. Open with the medium convention such as "
    "'Full-color outdoor photograph, ...'. Typical length 100 to 350 words."
)

MAX_HISTORY = 30


def log(msg: str) -> None:
    print(f"[image-sidecar] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Job model
# ---------------------------------------------------------------------------
class Job:
    def __init__(self, params: dict[str, Any], system_prompt: str,
                 model_id: str = "flux3-klein", model: dict[str, Any] | None = None):
        self.id = uuid.uuid4().hex
        self.params = params
        self.system_prompt = system_prompt
        self.model_id = model_id
        self.model = model or {}
        self.phase = "queued"          # queued|expanding|sampling|saving|done|error|cancelled
        self.progress = 0.0
        self.step = 0
        defaults = (self.model.get("defaults") or {})
        self.total_steps = int(params.get("steps") or defaults.get("steps") or 16)
        self.node = ""
        self.prompt_id = ""
        self.expand_prompt_id = ""
        self.expanded_caption: str | None = None
        self.images: list[dict[str, str]] = []
        self.error: str | None = None
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.cancel_requested = False

    def touch(self) -> None:
        self.updated_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "jobId": self.id,
            "phase": self.phase,
            "progress": round(self.progress, 1),
            "step": self.step,
            "totalSteps": self.total_steps,
            "modelId": self.model_id,
            "modelName": (self.model.get("name") or self.model_id),
            "node": self.node,
            "promptId": self.prompt_id,
            "expandedCaption": self.expanded_caption,
            "images": self.images,
            "error": self.error,
            "elapsedMs": int((self.updated_at - self.created_at) * 1000),
            "params": {
                "prompt": self.params.get("prompt", ""),
                "width": self.params.get("width", 1024),
                "height": self.params.get("height", 1024),
                "steps": self.params.get("steps", 16),
                "cfg": self.params.get("cfg", 1.0),
                "seed": self.params.get("seed"),
                "expand": bool(self.params.get("expand", False)),
                "modelId": self.model_id,
            },
        }


# ---------------------------------------------------------------------------
# Workflow builders — config-driven from image_models.json.
# Node ids mirror the P0-verified FLUX3 graph. Model families differ only in
# their loader heads / latent node / optional shift node, so the shared tail
# (encode → sample → decode → save) is identical.
# ---------------------------------------------------------------------------
def build_image_prompt(caption: str, negative: str, p: dict[str, Any],
                       model: dict[str, Any]) -> dict[str, Any]:
    seed = p.get("seed") or int(time.time_ns() % 9_000_000_000_000)
    prefix = (p.get("filenamePrefix") or "basalt").strip() or "basalt"
    comp = model.get("components") or {}
    defaults = model.get("defaults") or {}
    family = model.get("family") or "flux3"
    steps = int(p.get("steps") or defaults.get("steps") or 16)
    cfg = p.get("cfg")
    if cfg is None:
        cfg = defaults.get("cfg", 1.0)
    sampler = p.get("sampler") or defaults.get("sampler") or "euler"
    scheduler = p.get("scheduler") or defaults.get("scheduler") or "simple"

    graph: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": comp.get("unet") or FLUX3_UNET, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": comp.get("clip") or FLUX3_CLIP,
            "type": comp.get("clipType") or "flux3"}},
        "3": {"class_type": "VAELoader", "inputs": {
            "vae_name": comp.get("vae") or FLUX3_VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": caption, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": negative or "", "clip": ["2", 0]}},
    }

    latent_node = model.get("latentNode") or "EmptyFlux2LatentImage"
    graph["6"] = {"class_type": latent_node, "inputs": {
        "width": int(p.get("width") or 1024),
        "height": int(p.get("height") or 1024),
        "batch_size": 1}}

    # Sampler/tail node ids stay at 7/8/9 for every family so the WS progress
    # filter and executing-node heuristics remain valid.
    model_ref: list[Any] = ["1", 0]
    if family == "qwen_image":
        graph["10"] = {"class_type": "ModelSamplingAuraFlow",
                       "inputs": {"model": model_ref,
                                  "shift": defaults.get("shift", 3.1)}}
        model_ref = ["10", 0]
    graph["7"] = {"class_type": "KSampler", "inputs": {
        "seed": int(seed), "steps": steps, "cfg": float(cfg),
        "sampler_name": sampler, "scheduler": scheduler,
        "model": model_ref, "positive": ["4", 0], "negative": ["5", 0],
        "latent_image": ["6", 0], "denoise": 1.0}}
    graph["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}}
    graph["9"] = {"class_type": "SaveImage", "inputs": {
        "filename_prefix": prefix, "images": ["8", 0]}}
    return graph


def build_expand_prompt(user_prompt: str, system: str, width: int, height: int,
                        upsampler: str | None = None) -> dict[str, Any]:
    canvas = f"TARGET CANVAS: {width}:{height}\n{user_prompt}"
    return {
        "1": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": upsampler or FLUX3_UPSAMPLER, "type": "flux3", "device": "default"}},
        "2": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": system}},
        "3": {"class_type": "TextGenerate", "inputs": {
            "clip": ["1", 0], "prompt": canvas, "max_length": 3584,
            "sampling_mode": "on",
            "sampling_mode.temperature": 1.0, "sampling_mode.top_k": 1,
            "sampling_mode.top_p": 0.95, "sampling_mode.min_p": 0.0,
            "sampling_mode.repetition_penalty": 1.0, "sampling_mode.seed": 0,
            "sampling_mode.presence_penalty": 1.5,
            "thinking": False, "use_default_template": True, "mtp": "off",
            "system_prompt": ["2", 0]}},
        "4": {"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}},
    }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class Engine:
    def __init__(self, comfy_url: str, system_prompt: str, client_id: str,
                 catalog: dict[str, Any] | None = None):
        self.comfy_url = comfy_url.rstrip("/")
        self.system_prompt = system_prompt
        self.client_id = client_id or "basalt-sidecar"
        self.catalog = catalog or copy.deepcopy(FALLBACK_CATALOG)
        self.session: ClientSession | None = None
        self.current: Job | None = None
        self.history: list[Job] = []
        self._ws_task: asyncio.Task | None = None

    def model_list(self) -> list[dict[str, Any]]:
        return [{
            "id": m.get("id", ""),
            "name": m.get("name", m.get("id", "")),
            "shortName": m.get("shortName", m.get("id", "")),
            "description": m.get("description", ""),
            "family": m.get("family", "flux3"),
            "defaults": m.get("defaults", {}),
            "supportsExpand": bool(m.get("supportsExpand", False)),
            "isDefault": i == 0,
        } for i, m in enumerate(self.catalog.get("models", []))]

    # -- lifecycle ----------------------------------------------------------
    async def start(self) -> None:
        timeout = ClientTimeout(total=300)
        self.session = ClientSession(timeout=timeout)

    async def close(self) -> None:
        if self.current and self.current.phase not in ("done", "error", "cancelled"):
            await self.cancel()
        if self._ws_task and not self._ws_task.done():
            self._ws_task.cancel()
        if self.session and not self.session.closed:
            await self.session.close()

    def add_history(self, job: Job) -> None:
        self.history.insert(0, job)
        del self.history[MAX_HISTORY:]

    # -- ComfyUI HTTP -------------------------------------------------------
    async def post_prompt(self, prompt: dict[str, Any]) -> str:
        assert self.session is not None
        async with self.session.post(
            f"{self.comfy_url}/prompt",
            json={"prompt": prompt, "client_id": self.client_id},
        ) as resp:
            body = await resp.json(content_type=None)
            if resp.status != 200:
                raise RuntimeError(f"ComfyUI 拒绝任务（HTTP {resp.status}）：{str(body)[:300]}")
            pid = body.get("prompt_id")
            if not pid:
                raise RuntimeError(f"提交响应缺少 prompt_id：{str(body)[:300]}")
            return str(pid)

    async def fetch_history(self, prompt_id: str) -> dict[str, Any] | None:
        assert self.session is not None
        try:
            async with self.session.get(f"{self.comfy_url}/history/{prompt_id}") as resp:
                data = await resp.json(content_type=None)
                return data.get(prompt_id)
        except (ClientError, ValueError, asyncio.TimeoutError):
            return None

    async def comfy_alive(self) -> bool:
        assert self.session is not None
        try:
            async with self.session.get(f"{self.comfy_url}/system_stats") as resp:
                return resp.status == 200
        except (ClientError, asyncio.TimeoutError):
            return False

    @staticmethod
    def extract_text(item: dict[str, Any]) -> str | None:
        for _nid, out in (item.get("outputs") or {}).items():
            txt = out.get("text")
            if txt is None:
                continue
            if isinstance(txt, list):
                joined = "\n".join(str(x) for x in txt)
            else:
                joined = str(txt)
            if joined.strip():
                return joined.strip()
        return None

    @staticmethod
    def extract_images(item: dict[str, Any]) -> list[dict[str, str]]:
        found: list[dict[str, str]] = []
        for _nid, out in (item.get("outputs") or {}).items():
            for img in out.get("images") or []:
                found.append({
                    "filename": str(img.get("filename", "")),
                    "subfolder": str(img.get("subfolder", "")),
                    "type": str(img.get("type", "output")),
                })
        return found

    # -- WebSocket progress listener ---------------------------------------
    async def ws_listener(self, job: Job) -> None:
        """Connect /ws and translate ComfyUI events into real progress fields."""
        assert self.session is not None
        ws_url = self.comfy_url.replace("http://", "ws://").replace("https://", "wss://")
        ws_url = f"{ws_url}/ws?clientId={self.client_id}"
        try:
            async with self.session.ws_connect(ws_url, heartbeat=20) as ws:
                log(f"WS connected for job {job.id[:8]}")
                async for msg in ws:
                    if job.cancel_requested:
                        break
                    if msg.type != WSMsgType.TEXT:
                        if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                            break
                        continue
                    try:
                        packet = json.loads(msg.data)
                    except (ValueError, TypeError):
                        continue
                    self._handle_ws_event(job, packet)
        except asyncio.CancelledError:
            raise
        except (ClientError, OSError) as exc:
            log(f"WS error for job {job.id[:8]}: {exc}")
        finally:
            log(f"WS closed for job {job.id[:8]}")

    def _handle_ws_event(self, job: Job, packet: dict[str, Any]) -> None:
        etype = packet.get("type")
        data = packet.get("data") or {}
        pid = data.get("prompt_id") or data.get("promptId")

        if etype == "progress":
            # ComfyUI classic: {value, max, prompt_id, node}
            if pid == job.prompt_id:
                maxv = float(data.get("max") or 0)
                # max=1 means a text/utility node, not the KSampler loop.
                if maxv < 2:
                    return
                value = float(data.get("value") or 0)
                job.step = int(value)
                job.total_steps = int(maxv)
                job.node = str(data.get("node") or "")
                fraction = min(1.0, value / maxv)
                job.progress = 15.0 + 75.0 * fraction   # sampling band 15..90
                job.phase = "sampling"
                job.touch()
            return

        if etype == "progress_state":
            # Newer ComfyUI: {prompt_id, nodes: {id: {value,max,state}}}.
            # Only treat a node as the sampler when its max matches the KSampler
            # step count; TextGenerate/CLIPTextEncode report max=1 and would
            # otherwise overwrite the real step counters with 1/1.
            if pid != job.prompt_id:
                return
            nodes = data.get("nodes") or {}
            for nid, st in nodes.items():
                maxv = float(st.get("max") or 0)
                if maxv < 2 or int(nid) == 3:  # node 3 = text encode in our graph
                    continue
                value = float(st.get("value") or 0)
                job.step = int(value)
                job.total_steps = int(maxv)
                job.node = str(nid)
                fraction = min(1.0, value / maxv)
                job.progress = 15.0 + 75.0 * fraction
                job.phase = "sampling"
                job.touch()
            return

        if etype == "executing":
            node = data.get("node")
            if pid and pid != job.prompt_id and pid != job.expand_prompt_id:
                return
            if node is None:
                return
            job.node = str(node)
            if pid == job.expand_prompt_id:
                job.phase = "expanding"
                job.progress = max(job.progress, 4.0)
            elif str(node) in ("8",):
                job.phase = "saving"      # VAEDecode -> nearly done
                job.progress = max(job.progress, 92.0)
            elif str(node) in ("9",):
                job.phase = "saving"
                job.progress = max(job.progress, 95.0)
            job.touch()

    # -- job orchestration --------------------------------------------------
    async def run_job(self, job: Job) -> None:
        try:
            # Start WS listener before submitting, so we don't miss early steps.
            self._ws_task = asyncio.create_task(self.ws_listener(job))
            await asyncio.sleep(0.15)

            caption = str(job.params.get("prompt") or "")
            if bool(job.params.get("expand")) and job.model.get("supportsExpand", False):
                job.phase = "expanding"
                job.progress = 4.0
                job.touch()
                log(f"job {job.id[:8]} expanding Chinese prompt")
                job.expand_prompt_id = await self.post_prompt(build_expand_prompt(
                    caption, job.system_prompt,
                    int(job.params.get("width") or 1024),
                    int(job.params.get("height") or 1024),
                    job.model.get("upsampler"),
                ))
                expanded = await self._poll_text(job.expand_prompt_id, timeout=180)
                if expanded:
                    caption = expanded
                    job.expanded_caption = expanded
                    log(f"job {job.id[:8]} caption ready ({len(expanded)} chars)")
                job.progress = 12.0
                job.touch()

            if job.cancel_requested:
                job.phase = "cancelled"
                job.touch()
                return

            job.phase = "sampling"
            job.progress = 15.0
            job.touch()
            negative = str(job.params.get("negativePrompt") or "")
            if not negative:
                negative = str(job.model.get("defaultNegative") or "")
            image_prompt = build_image_prompt(caption, negative, job.params, job.model)
            job.prompt_id = await self.post_prompt(image_prompt)
            log(f"job {job.id[:8]} submitted image prompt {job.prompt_id[:8]} on {job.model_id}")
            images = await self._poll_images(job.prompt_id, timeout=300)
            if job.cancel_requested:
                job.phase = "cancelled"
                job.touch()
                return
            if not images:
                raise RuntimeError("出图超时，请查看 ComfyUI 日志")
            job.images = images
            job.phase = "done"
            job.progress = 100.0
            job.step = job.total_steps
            job.touch()
            log(f"job {job.id[:8]} done: {len(images)} image(s)")
        except asyncio.CancelledError:
            job.phase = "cancelled"
            job.touch()
            raise
        except Exception as exc:  # noqa: BLE001 - surface any failure to UI
            job.phase = "error"
            job.error = str(exc)
            job.touch()
            log(f"job {job.id[:8]} ERROR: {exc}")
        finally:
            if self._ws_task and not self._ws_task.done():
                self._ws_task.cancel()
            self.add_history(job)
            if self.current is job:
                self.current = None

    async def _poll_text(self, prompt_id: str, timeout: int) -> str | None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.current and self.current.cancel_requested:
                return None
            item = await self.fetch_history(prompt_id)
            if item:
                status = item.get("status") or {}
                if status.get("status_str") == "error":
                    raise RuntimeError("提示词扩写失败，请查看 ComfyUI 日志")
                text = self.extract_text(item)
                if text:
                    return text
            await asyncio.sleep(0.6)
        return None

    async def _poll_images(self, prompt_id: str, timeout: int) -> list[dict[str, str]]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.current and self.current.cancel_requested:
                return []
            item = await self.fetch_history(prompt_id)
            if item:
                status = item.get("status") or {}
                if status.get("status_str") == "error":
                    raise RuntimeError("出图失败，请查看 ComfyUI 日志")
                images = self.extract_images(item)
                if images:
                    return images
            await asyncio.sleep(0.6)
        return []

    # -- image bytes (for OpenAI-compatible endpoint) -----------------------
    async def fetch_image_base64(self, image: dict[str, str]) -> str | None:
        assert self.session is not None
        import base64
        params = {
            "filename": image.get("filename", ""),
            "subfolder": image.get("subfolder", ""),
            "type": image.get("type", "output"),
        }
        try:
            async with self.session.get(f"{self.comfy_url}/view", params=params) as resp:
                if resp.status != 200:
                    return None
                data = await resp.read()
                return base64.b64encode(data).decode("ascii")
        except (ClientError, asyncio.TimeoutError):
            return None

    # -- cancel -------------------------------------------------------------
    async def cancel(self) -> bool:
        job = self.current
        if not job:
            return False
        job.cancel_requested = True
        job.phase = "cancelled"
        job.touch()
        assert self.session is not None
        try:
            async with self.session.post(f"{self.comfy_url}/queue", json={"clear": True}):
                pass
            async with self.session.post(f"{self.comfy_url}/interrupt"):
                pass
            log(f"job {job.id[:8]} cancelled")
            return True
        except (ClientError, asyncio.TimeoutError) as exc:
            log(f"cancel HTTP error: {exc}")
            return False


# ---------------------------------------------------------------------------
# HTTP handlers
# ---------------------------------------------------------------------------
async def healthz(request: web.Request) -> web.Response:
    engine: Engine = request.app["engine"]
    alive = await engine.comfy_alive()
    return web.json_response({
        "status": "ok" if alive else "degraded",
        "comfyui": engine.comfy_url,
        "comfyuiAlive": alive,
        "activeJob": engine.current.id if engine.current else None,
        "version": "1.0.0",
    })


async def models_list(request: web.Request) -> web.Response:
    engine: Engine = request.app["engine"]
    return web.json_response({
        "models": engine.model_list(),
        "currentModelId": (engine.current.model_id if engine.current else None),
    })


def create_job(engine: Engine, params: dict[str, Any]) -> tuple[Job | None, str | None]:
    """Validate + normalize params, then start a job. Returns (job, error)."""
    if engine.current and engine.current.phase not in ("done", "error", "cancelled"):
        return None, "已有一个生成任务在进行中"
    if not str(params.get("prompt") or "").strip():
        return None, "提示词不能为空"
    try:
        model_id, model = find_model(engine.catalog, str(params.get("model") or ""))
    except ValueError as exc:
        return None, str(exc)
    defaults = model.get("defaults") or {}
    if not params.get("steps"):
        params["steps"] = defaults.get("steps", 16)
    if params.get("cfg") in (None, ""):
        params["cfg"] = defaults.get("cfg", 1.0)
    job = Job(params, engine.system_prompt, model_id, model)
    engine.current = job
    asyncio.create_task(engine.run_job(job))
    return job, None


async def generate(request: web.Request) -> web.Response:
    engine: Engine = request.app["engine"]
    try:
        params = await request.json()
    except ValueError:
        return web.json_response({"error": "请求不是合法 JSON"}, status=400)
    job, error = create_job(engine, params)
    if error:
        return web.json_response({"error": error}, status=409)
    assert job is not None
    return web.json_response({
        "jobId": job.id, "modelId": job.model_id, "modelName": job.model.get("name", job.model_id)})


async def openai_images_generations(request: web.Request) -> web.Response:
    """OpenAI-compatible POST /v1/images/generations — blocks until done.

    Request:  {prompt, model?, n?, size?}
    Response: {created, model, data: [{b64_json, revised_prompt}]}
    """
    engine: Engine = request.app["engine"]
    try:
        body = await request.json()
    except ValueError:
        return web.json_response({"error": {"message": "请求不是合法 JSON", "type": "invalid_request_error"}}, status=400)
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        return web.json_response({"error": {"message": "prompt 不能为空", "type": "invalid_request_error"}}, status=400)

    size = str(body.get("size") or "1024x1024")
    try:
        width, height = (int(x) for x in size.lower().split("x"))
    except ValueError:
        width = height = 1024

    params = {
        "prompt": prompt,
        "model": str(body.get("model") or ""),
        "width": width, "height": height,
        "expand": bool(body.get("expand", True)),
        "filenamePrefix": "basalt-api",
    }
    job, error = create_job(engine, params)
    if error:
        return web.json_response({"error": {"message": error, "type": "invalid_request_error"}}, status=409)
    assert job is not None

    deadline = time.time() + 600
    while time.time() < deadline:
        phase = job.phase
        if phase == "done":
            data = []
            for img in job.images:
                b64 = await engine.fetch_image_base64(img)
                if b64:
                    data.append({"b64_json": b64, "revised_prompt": job.expanded_caption or prompt})
            return web.json_response({
                "created": int(job.created_at),
                "model": job.model_id,
                "data": data,
            })
        if phase in ("error", "cancelled"):
            msg = job.error or ("已取消" if phase == "cancelled" else "生成失败")
            return web.json_response({"error": {"message": msg, "type": "generation_error"}}, status=500)
        await asyncio.sleep(0.4)
    return web.json_response({"error": {"message": "生成超时", "type": "timeout"}}, status=504)


async def get_job(request: web.Request) -> web.Response:
    engine: Engine = request.app["engine"]
    job_id = request.match_info["job_id"]
    if engine.current and engine.current.id == job_id:
        return web.json_response(engine.current.to_dict())
    for job in engine.history:
        if job.id == job_id:
            return web.json_response(job.to_dict())
    return web.json_response({"error": "找不到任务"}, status=404)


async def list_jobs(request: web.Request) -> web.Response:
    engine: Engine = request.app["engine"]
    jobs = ([engine.current] if engine.current else []) + engine.history
    return web.json_response({"jobs": [j.to_dict() for j in jobs]})


async def cancel(request: web.Request) -> web.Response:
    engine: Engine = request.app["engine"]
    ok = await engine.cancel()
    return web.json_response({"ok": ok})


# ---------------------------------------------------------------------------
# App factory (importable for unit tests)
# ---------------------------------------------------------------------------
def create_app(engine: Engine) -> web.Application:
    app = web.Application()
    app["engine"] = engine
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/models", models_list)
    app.router.add_post("/generate", generate)
    app.router.add_get("/job/{job_id}", get_job)
    app.router.add_get("/jobs", list_jobs)
    app.router.add_post("/cancel", cancel)
    app.router.add_post("/v1/images/generations", openai_images_generations)
    app.router.add_get("/v1/models", models_list)

    async def on_startup(_app: web.Application) -> None:
        await engine.start()

    async def on_cleanup(_app: web.Application) -> None:
        await engine.close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


# ---------------------------------------------------------------------------
# Pure function tests-friendly builders are above; CLI below
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Basalt image-generation sidecar")
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument("--port", type=int, default=8189)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--client-id", default="basalt-sidecar")
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--models-catalog", default="")
    args = parser.parse_args()

    system = FALLBACK_SYSTEM
    if args.system_prompt and Path(args.system_prompt).is_file():
        try:
            loaded = Path(args.system_prompt).read_text(encoding="utf-8").strip()
            if loaded:
                system = loaded
        except OSError as exc:
            log(f"system prompt read failed: {exc}")

    global CATALOG
    CATALOG = load_catalog(args.models_catalog)
    engine = Engine(args.comfy_url, system, args.client_id, CATALOG)
    log(f"ComfyUI={args.comfy_url} listen={args.host}:{args.port} "
        f"system_prompt={len(system)} chars models={len(engine.model_list())}")
    web.run_app(create_app(engine), host=args.host, port=args.port, print=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
