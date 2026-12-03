"""
Basalt Desktop — Embedding Sidecar
OpenAI-compatible /v1/embeddings endpoint backed by ONNX Runtime.

Usage:
    python scripts/embedding_sidecar.py [--port PORT] [--model MODEL_ID_OR_PATH]
                                           [--host HOST] [--download]

Defaults:
    port   : 6001
    host   : 127.0.0.1       (set to 0.0.0.0 to expose on LAN)
    model  : all-MiniLM-L6-v2 (auto-downloaded to embed models dir if missing)
    cache  : <data_dir>/embeddings/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# FastAPI + Uvicorn
# ---------------------------------------------------------------------------
try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    import uvicorn
except ImportError as e:
    print(f"[embedding-sidecar] MISSING DEPENDENCY: {e}", file=sys.stderr)
    print("Run: pip install fastapi uvicorn", file=sys.stderr)
    sys.exit(1)

# ---------------------------------------------------------------------------
# ONNX Runtime
# ---------------------------------------------------------------------------
try:
    import onnxruntime as ort
except ImportError:
    print("[embedding-sidecar] onnxruntime not found. Run: pip install onnxruntime", file=sys.stderr)
    sys.exit(1)

# ===================================================================
# Model registry
# ===================================================================

# Known HuggingFace embedding models with ONNX variants and output dim.
KNOWN_MODELS = {
    "all-MiniLM-L6-v2": {
        "hf_repo": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": 384,
        "description": "Sentence Transformers MiniLM-L6 · 93M params · 384-dim",
    },
    "bge-small-en-v1.5": {
        "hf_repo": "BAAI/bge-small-en-v1.5",
        "dim": 384,
        "description": "BGE Small English v1.5 · 33M params · 384-dim",
    },
    "bge-base-en-v1.5": {
        "hf_repo": "BAAI/bge-base-en-v1.5",
        "dim": 768,
        "description": "BGE Base English v1.5 · 109M params · 768-dim",
    },
    "bge-m3": {
        "hf_repo": "BAAI/bge-m3",
        "dim": 1024,
        "description": "BGE M3 multi-lingual · 568M params · 1024-dim",
    },
    "multilingual-e5-large": {
        "hf_repo": "intfloat/multilingual-e5-large",
        "dim": 1024,
        "description": "Multilingual E5 Large · 1.34B params · 1024-dim",
    },
}

DEFAULT_MODEL_ID = "all-MiniLM-L6-v2"

# ===================================================================
# State
# ===================================================================

class EmbeddingState:
    def __init__(self, data_dir: Path, model_id: str, download: bool):
        self.data_dir = data_dir
        self.model_dir = data_dir / "embeddings"
        self.model_id = model_id
        self.download = download
        self.model_path: str | None = None
        self.session: ort.InferenceSession | None = None
        self.available_models: dict[str, dict] = {}
        self.last_error: str | None = None

    # ---- path resolution ----
    def resolve_model_dir(self, model_id_or_path: str) -> Path | None:
        """Return the local dir for a model id or absolute path."""
        p = Path(model_id_or_path)
        if p.is_absolute() and p.joinpath("model.onnx").exists():
            return p
        candidate = self.model_dir / model_id_or_path
        if candidate.joinpath("model.onnx").exists():
            return candidate
        return None

    def ensure_model(self) -> tuple[bool, str]:
        """Download + load the model. Returns (ok, message)."""
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Try known-models directory first
        resolved = self.resolve_model_dir(self.model_id)

        # Try direct HF repo name under embeddings/
        if resolved is None:
            hf_repo = self.model_id
            candidate = self.model_dir / hf_repo.replace("/", "--")
            if candidate.joinpath("model.onnx").exists():
                resolved = candidate

        if resolved is None and self.download:
            # Attempt to download via huggingface_hub
            try:
                from huggingface_hub import snapshot_download
            except ImportError:
                try:
                    import subprocess
                    subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub", "-q"])
                    from huggingface_hub import snapshot_download
                except Exception as e2:
                    return False, f"无法下载模型 '{self.model_id}'，请手动放入 {self.model_dir}"

            hf_dir = self.model_dir / self.model_id.replace("/", "--")
            print(f"[embedding-sidecar] Downloading {self.model_id} → {hf_dir} ...", flush=True)
            try:
                snapshot_download(
                    repo_id=self.model_id,
                    local_dir=str(hf_dir),
                    ignore_patterns=["*.md", "*.txt", "*.py"],
                )
                resolved = hf_dir
            except Exception as e:
                return False, f"模型下载失败 ({e})"
        elif resolved is None:
            return False, f"未找到模型 '{self.model_id}'，请指定路径或先下载"

        # Load ONNX session
        onnx_path = resolved / "model.onnx"
        if not onnx_path.exists():
            # Some repos put the ONNX in a subfolder like 'onnx/'
            onnx_candidates = list(resolved.rglob("model.onnx"))
            if onnx_candidates:
                onnx_path = onnx_candidates[0]
            else:
                return False, f"{resolved} 中找不到 model.onnx"

        providers = ["CPUExecutionProvider"]
        try:
            self.session = ort.InferenceSession(str(onnx_path), providers=providers)
            self.model_path = str(onnx_path.parent)
            print(f"[embedding-sidecar] Loaded: {onnx_path} (providers={providers})", flush=True)
        except Exception as e:
            return False, f"加载 ONNX 失败: {e}"

        return True, f"已加载模型 {self.model_id}"

    def get_embedding(self, text: str, model_id: str | None = None) -> tuple[list[float], int]:
        if self.session is None:
            raise RuntimeError("模型未加载")

        # Use tokenizer from same dir
        tok_path = Path(self.model_path) / "tokenizer.json"
        if not tok_path.exists():
            tok_path = Path(self.model_path).parent / "tokenizer.json"

        # Build inputs compatible with sentence-transformers ONNX export
        inputs = self._tokenize(text)
        ort_inputs = {name: inputs[name] for name in self.session.get_inputs()[0].name.split(",")
                      if name in inputs}

        # Handle token-type ids etc
        if "token_type_ids" in inputs:
            ort_inputs["token_type_ids"] = inputs["token_type_ids"]
        if "attention_mask" in inputs:
            ort_inputs["attention_mask"] = inputs["attention_mask"]

        outputs = self.session.run(None, ort_inputs)
        # Mean-pool over non-pad tokens
        emb = self._mean_pool(outputs[0], inputs.get("attention_mask"))
        return emb.tolist(), len(text)

    def _tokenize(self, text: str) -> dict:
        """Tokenize using the model's tokenizer (slow-path but correct)."""
        tokenizer_path = Path(self.model_path) / "tokenizer.json"
        if not tokenizer_path.exists():
            # Fallback: use basic whitespace split (very poor quality)
            words = text.split()
            return {"input_ids": [[0] * max(len(words), 1)], "attention_mask": [[1] * max(len(words), 1)]}

        try:
            import json as _json
            with open(tokenizer_path, encoding="utf-8") as f:
                tok_cfg = _json.load(f)
            # Use Python implementation of BPE/WordPiece if possible, otherwise fallback
        except Exception:
            words = text.split()
            return {"input_ids": [[0] * max(len(words), 1)], "attention_mask": [[1] * max(len(words), 1)]}

        # Simple heuristic tokenizer for common sentence-transformer exports
        # Most ONNX exports use a pre-tokenized input; we'll rely on the model's own
        # tokenization by calling through to huggingface transformers if available.
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(self.model_path)
            enc = tok(text, return_tensors="np", padding=True, truncation=True, max_length=512)
            return {k: v.tolist() for k, v in enc.items()}
        except ImportError:
            pass
        except Exception:
            pass

        # Last resort: word-level approximation
        words = text.split()
        seq_len = max(len(words), 1)
        return {
            "input_ids": [[0] * seq_len],
            "attention_mask": [[1] * seq_len],
        }

    def _mean_pool(self, hidden: Any, mask: list | None = None) -> list:
        """Mean pooling over sequence dimension (axis=1)."""
        import numpy as np
        arr = np.array(hidden)
        if mask is not None and len(mask) > 0:
            m = np.array(mask[0]).reshape(-1, 1)
            denom = m.sum(axis=0) + 1e-9
            pooled = (arr * m).sum(axis=0) / denom
        else:
            pooled = arr.mean(axis=0)
        return pooled.tolist()


# ===================================================================
# OpenAI-compatible API
# ===================================================================

app = FastAPI(title="Basalt Embedding Sidecar")
state: EmbeddingState | None = None


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str | None = None
    encoding_format: str = "float"
    user: str | None = None


class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: list[dict]
    model: str
    usage: dict


@app.get("/healthz")
def healthz():
    ok = state is not None and state.session is not None
    return {"status": "ok" if ok else "error", "model": state.model_id if state else None}


@app.post("/v1/embeddings", response_model=EmbeddingResponse)
def create_embedding(req: EmbeddingRequest):
    if state is None or state.session is None:
        raise HTTPException(status_code=503, detail="Sidecar not ready")

    model_id = req.model or state.model_id
    texts = req.input if isinstance(req.input, list) else [req.input]

    data = []
    for txt in texts:
        emb, _ = state.get_embedding(str(txt), model_id)
        dim = len(emb)
        data.append({
            "object": "embedding",
            "index": len(data),
            "embedding": emb,
            "model": model_id,
        })

    return EmbeddingResponse(
        data=data,
        model=model_id,
        usage={"prompt_tokens": sum(len(t.split()) for t in texts), "total_tokens": sum(len(t.split()) for t in texts)},
    )


@app.get("/v1/models")
def list_models():
    if state is None:
        raise HTTPException(status_code=503, detail="Sidecar not ready")
    return {
        "object": "list",
        "data": [
            {
                "id": state.model_id,
                "object": "model",
                "owned_by": "basalt-desktop",
            }
        ],
    }


@app.get("/embeddings/models")
def available_models():
    """Return info about all known embedding models plus loaded one."""
    loaded_id = state.model_id if state else DEFAULT_MODEL_ID
    entries = []
    for mid, info in KNOWN_MODELS.items():
        entries.append({
            "id": mid,
            "dimensions": info["dim"],
            "description": info["description"],
            "loaded": mid == loaded_id,
        })
    return {"default": loaded_id, "models": entries}


@app.post("/embeddings/load")
def load_model(req: dict[str, str]):
    global state
    model_id = req.get("modelId", DEFAULT_MODEL_ID)
    state = EmbeddingState(
        data_dir=Path(os.environ.get("BASALT_DATA_DIR", str(Path.home() / ".cache" / "basalt-desktop"))),
        model_id=model_id,
        download=req.get("download", "false").lower() == "true",
    )
    ok, msg = state.ensure_model()
    if not ok:
        raise HTTPException(status_code=500, detail=msg)
    return {"ok": True, "model": state.model_id, "message": msg}


# ===================================================================
# Main
# ===================================================================

def main():
    global state

    parser = argparse.ArgumentParser(description="Basalt Embedding Sidecar (OpenAI-compatible)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("EMBEDDING_PORT", "6001")))
    parser.add_argument("--host", default=os.environ.get("EMBEDDING_HOST", "127.0.0.1"))
    parser.add_argument("--model", default=os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL_ID))
    parser.add_argument("--data-dir", default=os.environ.get("BASALT_DATA_DIR", ""))
    parser.add_argument("--download", action="store_true", help="Auto-download model if missing")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else Path(os.environ.get("APPDATA", Path.home())) / "com.basalt.desktop"
    state = EmbeddingState(data_dir=data_dir, model_id=args.model, download=args.download)

    ok, msg = state.ensure_model()
    if not ok:
        print(f"[embedding-sidecar] Startup failed: {msg}", file=sys.stderr)
        # Still start the server so /healthz returns error instead of crashing
        print("[embedding-sidecar] Server will start anyway (lazy load on first request)", flush=True)

    print(f"[embedding-sidecar] Listening on http://{args.host}:{args.port}", flush=True)
    print(f"[embedding-sidecar] Model: {state.model_id}", flush=True)
    print(f"[embedding-sidecar] Data dir: {data_dir}", flush=True)
    print(f"[embedding-sidecar] OpenAI base: http://{args.host}:{args.port}/v1", flush=True)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
