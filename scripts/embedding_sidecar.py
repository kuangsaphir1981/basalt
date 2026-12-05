"""
Basalt Desktop — Embedding Sidecar
OpenAI-compatible /v1/embeddings endpoint.

DESIGN NOTE (2026-12-04):
    The previous version required fastapi + uvicorn + pydantic at import time.
    On a fresh Windows install none of those exist, so the sidecar exited(1)
    before it ever opened a socket — the UI showed "已停止" and the test
    button failed with "Failed to fetch".  This version uses ONLY the Python
    standard library for HTTP, so it always starts.  ONNX inference is used
    when available; otherwise a deterministic hash embedding keeps the
    endpoint functional (clearly reported as mode="fallback").

Usage:
    python scripts/embedding_sidecar.py [--port PORT] [--model MODEL_ID_OR_PATH]
                                        [--host HOST] [--data-dir DIR]
                                        [--download]

Endpoints:
    GET  /healthz
    GET  /v1/models
    POST /v1/embeddings
    GET  /embeddings/models
    POST /embeddings/load
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

# Rust redirects our stdout/stderr to a log file. Force UTF-8 so Chinese log
# lines never blow up on a cp936 Windows console handle.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Optional ONNX Runtime — the sidecar works without it (fallback mode).
# ---------------------------------------------------------------------------
try:
    import onnxruntime as ort
except Exception:  # ImportError or broken native DLL
    ort = None

try:
    import numpy as np
except Exception:
    np = None

# ===================================================================
# Model registry
# ===================================================================

KNOWN_MODELS = {
    # Recommended default: 300M multilingual model, Q4 ONNX ~197 MB.
    # onnx-community exports use external-data graphs, so both files are needed.
    "embeddinggemma-300m-q4": {
        "hf_repo": "onnx-community/embeddinggemma-300m-ONNX",
        "dim": 768,
        "onnx_file": "onnx/model_q4.onnx",
        "hf_files": [
            "onnx/model_q4.onnx", "onnx/model_q4.onnx_data",
            "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "added_tokens.json", "config.json",
        ],
        "description": "EmbeddingGemma 300M · Q4 · 100+ 语言",
        "languages": "100+ 语言（中/英/日/法/德/西等）",
        "size_mb": 197,
        "max_len": 2048,
        "prompt_query": "task: search result | query: ",
        "prompt_document": "title: none | text: ",
    },
    "bge-m3": {
        "hf_repo": "BAAI/bge-m3",
        "dim": 1024,
        "onnx_file": "onnx/model.onnx",
        "hf_files": [
            "onnx/model.onnx", "onnx/model.onnx_data",
            "tokenizer.json", "tokenizer_config.json", "config.json",
            "sentence_bert_config.json",
        ],
        "description": "BGE-M3 · 568M · 100+ 语言 · 稠密/稀疏/多向量",
        "languages": "100+ 语言（中文强）",
        "size_mb": 2162,
        "max_len": 8192,
    },
    "multilingual-e5-large": {
        "hf_repo": "intfloat/multilingual-e5-large",
        "dim": 1024,
        "onnx_file": "onnx/model.onnx",
        "hf_files": [
            "onnx/model.onnx", "onnx/model.onnx_data",
            "tokenizer.json", "tokenizer_config.json", "config.json",
            "sentence_bert_config.json",
        ],
        "description": "Multilingual E5 Large · 1.34B · 100+ 语言",
        "languages": "100+ 语言（跨语言检索经典款）",
        "size_mb": 2132,
        "max_len": 512,
    },
    "all-MiniLM-L6-v2": {
        "hf_repo": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": 384,
        "onnx_file": "onnx/model.onnx",
        "hf_files": [
            "onnx/model.onnx", "tokenizer.json", "tokenizer_config.json",
            "config.json", "sentence_bert_config.json",
        ],
        "description": "MiniLM-L6 · 93M · 英文通用（非多语言）",
        "languages": "英文为主",
        "size_mb": 86,
        "max_len": 512,
    },
    "bge-small-en-v1.5": {
        "hf_repo": "BAAI/bge-small-en-v1.5",
        "dim": 384,
        "onnx_file": "onnx/model.onnx",
        "hf_files": [
            "onnx/model.onnx", "tokenizer.json", "tokenizer_config.json",
            "config.json", "sentence_bert_config.json",
        ],
        "description": "BGE Small English v1.5 · 33M · 384-dim",
        "languages": "英文",
        "size_mb": 127,
        "max_len": 512,
    },
    "bge-base-en-v1.5": {
        "hf_repo": "BAAI/bge-base-en-v1.5",
        "dim": 768,
        "onnx_file": "onnx/model.onnx",
        "hf_files": [
            "onnx/model.onnx", "tokenizer.json", "tokenizer_config.json",
            "config.json", "sentence_bert_config.json",
        ],
        "description": "BGE Base English v1.5 · 109M · 768-dim",
        "languages": "英文",
        "size_mb": 416,
        "max_len": 512,
    },
}

DEFAULT_MODEL_ID = "embeddinggemma-300m-q4"
DEFAULT_DIM = 768
state_lock = threading.RLock()


def log(msg: str) -> None:
    print(f"[embedding-sidecar] {msg}", flush=True)


def _hf_token() -> str:
    """Prefer the token saved in Basalt settings, then HF_TOKEN env var."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    try:
        appdata = Path(os.environ.get("APPDATA", str(Path.home())))
        settings = json.loads(
            (appdata / "com.basalt.desktop" / "settings.json").read_text(encoding="utf-8")
        )
        return str(settings.get("hfToken") or settings.get("hf_token") or "").strip()
    except Exception:
        return ""


def hf_download(repo: str, rel_path: str, dest: Path, token: str = "") -> None:
    """Download one HF file with urllib only — no huggingface_hub required."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        log(f"已存在 {rel_path} ({dest.stat().st_size / 1048576:.1f} MB)，跳过")
        return
    url = f"https://huggingface.co/{repo}/resolve/main/{quote(rel_path)}"
    headers = {"User-Agent": "BasaltDesktop/0.1.6"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    part = dest.with_name(dest.name + ".part")
    last_step = -1
    for attempt in range(3):
        try:
            req = Request(url, headers=headers)
            with urlopen(req, timeout=120) as resp, part.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if total:
                        step = done * 10 // total
                        if step != last_step:
                            last_step = step
                            log(f"下载 {rel_path}: {step * 10}% ({done / 1048576:.1f}/{total / 1048576:.1f} MB)")
            if part.stat().st_size == 0:
                raise RuntimeError("下载结果为空")
            part.replace(dest)
            log(f"完成 {rel_path} ({dest.stat().st_size / 1048576:.1f} MB)")
            return
        except (HTTPError, URLError, TimeoutError, RuntimeError) as e:
            if part.exists():
                try:
                    part.unlink()
                except Exception:
                    pass
            if attempt == 2:
                raise RuntimeError(f"下载 {rel_path} 失败: {e}") from e
            log(f"下载 {rel_path} 失败，{2 ** attempt}s 后重试: {e}")
            time.sleep(2 ** attempt)


# ===================================================================
# State
# ===================================================================

class EmbeddingState:
    def __init__(self, data_dir: Path, model_id: str, download: bool):
        self.data_dir = data_dir
        self.model_dir = data_dir / "embeddings"
        self.model_id = model_id or DEFAULT_MODEL_ID
        self.download = download
        self.model_path: str | None = None
        self.session: Any = None
        self.input_names: list[str] = []
        self.tokenizer: Any = None
        self.mode = "fallback"          # "onnx" | "fallback"
        self.last_error: str | None = None

    def dimension(self) -> int:
        info = KNOWN_MODELS.get(self.model_id)
        return int(info["dim"]) if info else DEFAULT_DIM

    # ---- path resolution ----
    def resolve_model(self, model_id_or_path: str) -> tuple[Path, Path] | None:
        """Return (model_root, onnx_path). onnx_file may be nested/quantized."""
        info = KNOWN_MODELS.get(self.model_id, {})
        onnx_rel = info.get("onnx_file", "model.onnx")
        p = Path(model_id_or_path)
        roots = [p] if p.is_absolute() else [
            self.model_dir / model_id_or_path,
            self.model_dir / model_id_or_path.replace("/", "--"),
        ]
        for root in roots:
            if not root.exists():
                continue
            candidates = [root / onnx_rel, root / "model.onnx"]
            candidates.extend(sorted(root.rglob("*.onnx")))
            for candidate in candidates:
                if candidate.is_file():
                    return root, candidate
        return None

    def ensure_model(self) -> tuple[bool, str]:
        """Try to load a real ONNX model. Never fatal: caller falls back."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        resolved = self.resolve_model(self.model_id)

        if resolved is None and self.download:
            info = KNOWN_MODELS.get(self.model_id, {})
            repo = info.get("hf_repo") or self.model_id
            files = info.get("hf_files") or ["model.onnx"]
            hf_dir = self.model_dir / self.model_id.replace("/", "--")
            log(f"下载 {self.model_id} ({info.get('size_mb', '?')} MB) -> {hf_dir}")
            try:
                token = _hf_token()
                for rel in files:
                    hf_download(repo, rel, hf_dir / rel, token)
                resolved = self.resolve_model(str(hf_dir))
            except Exception as e:
                self.last_error = f"模型下载失败: {e}"
                return False, self.last_error

        if resolved is None:
            self.last_error = f"未找到本地模型 '{self.model_id}'（目录 {self.model_dir}）"
            return False, self.last_error
        root, onnx_path = resolved

        if ort is None or np is None:
            self.last_error = "onnxruntime/numpy 不可用，使用哈希降级模式"
            return False, self.last_error

        try:
            self.session = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
            self.input_names = [i.name for i in self.session.get_inputs()]
            self.model_path = str(onnx_path.parent)
            self._load_tokenizer(root, onnx_path.parent)
            self.mode = "onnx"
            log(f"Loaded ONNX: {onnx_path} (inputs={self.input_names})")
            return True, f"已加载模型 {self.model_id}"
        except Exception as e:
            self.last_error = f"加载 ONNX 失败: {e}"
            return False, self.last_error

    def _load_tokenizer(self, resolved: Path, onnx_dir: Path) -> None:
        """Prefer transformers; otherwise parse tokenizer.json (BPE or WordPiece)."""
        try:
            from transformers import AutoTokenizer
            self.tokenizer = ("hf", AutoTokenizer.from_pretrained(str(resolved)))
            log("Tokenizer: transformers.AutoTokenizer")
            return
        except Exception:
            pass

        tok_file = resolved / "tokenizer.json"
        if not tok_file.is_file():
            tok_file = onnx_dir / "tokenizer.json"
        if not tok_file.is_file():
            tok_file = onnx_dir.parent / "tokenizer.json"
        if tok_file.is_file():
            try:
                cfg = json.loads(tok_file.read_text(encoding="utf-8"))
                model_cfg = cfg.get("model", {})
                vocab = model_cfg.get("vocab") or {}
                if isinstance(vocab, dict) and vocab:
                    if model_cfg.get("type") == "BPE":
                        raw_merges = model_cfg.get("merges") or []
                        pairs = []
                        for item in raw_merges:
                            if isinstance(item, list) and len(item) == 2:
                                pairs.append((str(item[0]), str(item[1])))
                            elif isinstance(item, str):
                                parts = item.split()
                                if len(parts) == 2:
                                    pairs.append((parts[0], parts[1].removeprefix("##")))
                        rank = {pair: i for i, pair in enumerate(pairs)}
                        specials = {
                            str(t.get("content")): int(t["id"])
                            for t in cfg.get("added_tokens", [])
                            if t.get("special") and "id" in t
                        }
                        self.tokenizer = ("bpe", vocab, rank, specials, cfg)
                        log(f"Tokenizer: local BPE ({len(vocab)} tokens, {len(rank)} merges)")
                        return
                    merges = model_cfg.get("merges") or []
                    self.tokenizer = ("wordpiece", vocab, set(merges))
                    log(f"Tokenizer: local WordPiece ({len(vocab)} tokens)")
                    return
            except Exception as e:
                log(f"tokenizer.json 读取失败: {e}")

        log("Tokenizer: none — ONNX inputs will use a simple id fallback")

    # ---- inference ----
    def embed(self, text: str) -> list[float]:
        if self.mode == "onnx" and self.session is not None:
            try:
                return self._onnx_embed(text)
            except Exception as e:
                log(f"ONNX 推理失败，本次改用哈希降级: {e}")
        return self._hash_embed(text)

    def _hash_embed(self, text: str) -> list[float]:
        """Deterministic, dependency-free embedding. NOT semantic — fallback only."""
        dim = self.dimension()
        vec = [0.0] * dim
        tokens = re.findall(r"\w+", text.lower()) or [text.lower()]
        for tok in tokens:
            raw = hashlib.shake_256(tok.encode("utf-8", "replace")).digest(dim * 4)
            for i in range(dim):
                u = int.from_bytes(raw[i * 4:(i + 1) * 4], "little") / 4294967296.0
                vec[i] += u * 2.0 - 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [round(x / norm, 6) for x in vec]

    def _bpe_encode(self, text: str, tok: tuple) -> list[int]:
        """Minimal HuggingFace BPE: normalizer + rank-based merges + BOS/EOS."""
        _, vocab, rank, specials, cfg = tok
        normalizer = cfg.get("normalizer", {})
        if normalizer.get("type") == "Replace" and normalizer.get("pattern", {}).get("String") == " ":
            text = text.replace(" ", normalizer.get("content", "▁"))
        bos = specials.get("<bos>", vocab.get("<bos>"))
        eos = specials.get("<eos>", vocab.get("<eos>"))
        unk = vocab.get("<unk>", 3)

        ids: list[int] = []
        if bos is not None:
            ids.append(int(bos))
        for segment in text.split(" "):
            if not segment:
                continue
            symbols: list[str] = []
            for ch in segment:
                if ch in vocab:
                    symbols.append(ch)
                elif cfg.get("model", {}).get("byte_fallback", False):
                    for byte in ch.encode("utf-8"):
                        token = f"<0x{byte:02X}>"
                        symbols.append(token if token in vocab else "<unk>")
                else:
                    symbols.append("<unk>")
            while len(symbols) > 1:
                best_i = -1
                best_rank = None
                for i in range(len(symbols) - 1):
                    r = rank.get((symbols[i], symbols[i + 1]))
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank, best_i = r, i
                if best_i < 0:
                    break
                symbols[best_i:best_i + 2] = [symbols[best_i] + symbols[best_i + 1]]
            ids.extend(int(vocab.get(s, unk)) for s in symbols)
        if eos is not None:
            ids.append(int(eos))
        return ids

    def _tokenize_ids(self, text: str) -> tuple[list[int], list[int]]:
        max_len = int(KNOWN_MODELS.get(self.model_id, {}).get("max_len", 512))
        tok = self.tokenizer
        if tok and tok[0] == "hf":
            enc = tok[1](text, return_tensors="np", padding=True,
                         truncation=True, max_length=max_len)
            return enc["input_ids"].tolist()[0], enc["attention_mask"].tolist()[0]

        ids: list[int] = []
        if tok and tok[0] == "bpe":
            ids = self._bpe_encode(text, tok)
        elif tok and tok[0] == "wordpiece":
            _, vocab, _merges = tok
            unk = vocab.get("[UNK]", 0)
            for word in re.findall(r"\w+|[^\w\s]", text.lower()):
                if word in vocab:
                    ids.append(vocab[word])
                    continue
                # greedy longest-match-first WordPiece
                start, sub = 0, []
                while start < len(word):
                    end = len(word)
                    while end > start:
                        piece = word[start:end]
                        if start > 0:
                            piece = "##" + piece
                        if piece in vocab:
                            sub.append(vocab[piece])
                            break
                        end -= 1
                    if end == start:
                        sub.append(unk)
                        start += 1
                    else:
                        start = end
                ids.extend(sub)
        else:
            ids = [0] * max(len(text.split()), 1)
        ids = ids[:max_len] or [0]
        return ids, [1] * len(ids)

    def _onnx_embed(self, text: str) -> list[float]:
        ids, mask = self._tokenize_ids(text)
        batch_ids = [ids]
        batch_mask = [mask]
        feeds: dict[str, Any] = {}
        for name in self.input_names:
            low = name.lower()
            if "token_type" in low:
                feeds[name] = np.asarray([[0] * len(ids)], dtype=np.int64)
            elif "attention" in low or "mask" in low:
                feeds[name] = np.asarray(batch_mask, dtype=np.int64)
            else:
                feeds[name] = np.asarray(batch_ids, dtype=np.int64)
        out = self.session.run(None, feeds)[0]
        arr = np.asarray(out)
        if arr.ndim == 3:
            m = np.asarray(mask, dtype=np.float32).reshape(-1, 1)
            pooled = (arr[0] * m).sum(axis=0) / (m.sum(axis=0) + 1e-9)
        else:
            pooled = arr.reshape(-1)
        vec = pooled.tolist()
        norm = math.sqrt(sum(float(x) * float(x) for x in vec)) or 1.0
        return [round(float(x) / norm, 6) for x in vec]


# ===================================================================
# HTTP API (standard library only)
# ===================================================================

state: EmbeddingState | None = None
server_host = "127.0.0.1"
server_port = 6001


def compact(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep the sidecar log focused; requests are frequent (health poll).
        return

    def _reply(self, status: int, payload: Any) -> None:
        body = compact(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _body(self) -> Any:
        try:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            return {}

    def do_GET(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        with state_lock:
            cur = state
        if path == "/healthz":
            self._reply(200, {
                "status": "ok",
                "model": cur.model_id if cur else None,
                "mode": cur.mode if cur else "fallback",
                "ready": True,
            })
            return
        if path == "/v1/models":
            mid = cur.model_id if cur else DEFAULT_MODEL_ID
            self._reply(200, {"object": "list", "data": [
                {"id": mid, "object": "model", "owned_by": "basalt-desktop"}
            ]})
            return
        if path == "/embeddings/models":
            loaded = cur.model_id if cur else DEFAULT_MODEL_ID
            entries = [
                {"id": mid, "dimensions": info["dim"],
                 "description": info["description"],
                 "languages": info.get("languages", ""),
                 "sizeMb": info.get("size_mb", 0),
                 "loaded": mid == loaded}
                for mid, info in KNOWN_MODELS.items()
            ]
            self._reply(200, {"default": loaded, "models": entries})
            return
        self._reply(404, {"error": f"not found: {path}"})

    def do_POST(self) -> None:
        global state
        path = urlparse(self.path).path.rstrip("/") or "/"
        payload = self._body()
        if path == "/v1/embeddings":
            with state_lock:
                cur = state
            if cur is None:
                self._reply(503, {"error": "sidecar not ready"})
                return
            raw_input = payload.get("input", "")
            texts = raw_input if isinstance(raw_input, list) else [raw_input]
            texts = [str(t) for t in texts]
            model_id = payload.get("model") or cur.model_id
            info = KNOWN_MODELS.get(cur.model_id, {})
            input_type = str(payload.get("inputType") or payload.get("prompt") or "document").lower()
            prefix = (info.get("prompt_query", "") if input_type in ("query", "search", "search_query")
                      else info.get("prompt_document", ""))
            data = []
            for idx, txt in enumerate(texts):
                if prefix and not txt.startswith(prefix):
                    txt = prefix + txt
                vec = cur.embed(txt)
                data.append({
                    "object": "embedding", "index": idx,
                    "embedding": vec, "model": model_id,
                })
            total = sum(len(t.split()) for t in texts)
            self._reply(200, {
                "object": "list", "data": data, "model": model_id,
                "usage": {"prompt_tokens": total, "total_tokens": total},
            })
            return
        if path == "/embeddings/load":
            with state_lock:
                model_id = str(payload.get("modelId") or DEFAULT_MODEL_ID)
                new_state = EmbeddingState(
                    data_dir=state.data_dir if state else Path(os.environ.get("APPDATA", ".")),
                    model_id=model_id,
                    download=str(payload.get("download", "false")).lower() == "true",
                )
                ok, msg = new_state.ensure_model()
                state = new_state
            self._reply(200 if ok else 200, {
                "ok": ok, "model": model_id, "mode": new_state.mode,
                "message": msg,
            })
            return
        self._reply(404, {"error": f"not found: {path}"})

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()


# ===================================================================
# Main
# ===================================================================

def main() -> None:
    global state, server_host, server_port
    parser = argparse.ArgumentParser(description="Basalt Embedding Sidecar")
    parser.add_argument("--port", type=int, default=int(os.environ.get("EMBEDDING_PORT", "6001")))
    parser.add_argument("--host", default=os.environ.get("EMBEDDING_HOST", "127.0.0.1"))
    parser.add_argument("--model", default=os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL_ID))
    parser.add_argument("--data-dir", default=os.environ.get("BASALT_DATA_DIR", ""))
    parser.add_argument("--download", action="store_true", help="Auto-download model if missing")
    parser.add_argument("--download-only", action="store_true", help="Download then exit (no server)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else (
        Path(os.environ.get("APPDATA", str(Path.home()))) / "com.basalt.desktop"
    )
    server_host, server_port = args.host, args.port

    state = EmbeddingState(data_dir=data_dir, model_id=args.model, download=args.download)
    ok, msg = state.ensure_model()
    if not ok:
        log(f"模型未加载 ({msg})")
        log("FALLBACK MODE: deterministic hash embeddings (NOT semantic). "
            "放入 model.onnx + 安装 onnxruntime 即可切换到真实向量。")
    else:
        log(f"模式: ONNX 真实向量")

    if args.download_only:
        log(f"下载任务结束: {msg}")
        return

    log(f"Listening on http://{server_host}:{server_port}")
    log(f"Model: {state.model_id} · mode={state.mode} · dim={state.dimension()}")
    log(f"Data dir: {data_dir}")
    log(f"OpenAI base: http://{server_host}:{server_port}/v1")

    httpd = ThreadingHTTPServer((server_host, server_port), Handler)
    httpd.daemon_threads = True
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
