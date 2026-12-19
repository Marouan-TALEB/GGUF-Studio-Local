"""Starlette web server for GGUF Studio GUI."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import mimetypes
import os
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import filedialog
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from gguf_inspector import format_bytes, inspect_gguf
from llm_engine import GenerationParams, UnifiedLLMEngine, detect_backends

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

engine = UnifiedLLMEngine()


def _open_file_dialog(mode: str = "gguf") -> str:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if mode == "exe":
            path = filedialog.askopenfilename(
                title="Select llama-server executable",
                filetypes=[("Executables", "*.exe"), ("All files", "*.*")],
            )
        else:
            path = filedialog.askopenfilename(
                title="Select a .gguf LLM file",
                filetypes=[("GGUF Models", "*.gguf"), ("All files", "*.*")],
            )
        return path or ""
    finally:
        root.destroy()


async def homepage(request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


async def api_status(request: Request) -> JSONResponse:
    status = engine.get_status()
    backends = detect_backends(engine.llama_server_exe)
    return JSONResponse({"status": asdict(status), "backends": backends})


async def api_browse(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        body = {}
    mode = str(body.get("mode", "gguf"))
    selected = await asyncio.to_thread(_open_file_dialog, mode)
    return JSONResponse({"path": selected})


async def api_inspect(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        path = str(body.get("path", "")).strip().strip('"')
        if not path:
            return JSONResponse({"error": "No file path provided."}, status_code=400)
        info = await asyncio.to_thread(inspect_gguf, path)
        return JSONResponse(info)
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_load(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        path = str(body.get("path", "")).strip().strip('"')
        if not path:
            return JSONResponse({"error": "No .gguf file path provided."}, status_code=400)

        backend = str(body.get("backend", "ollama"))
        context_size = int(body.get("context_size", 4096))
        gpu_layers = int(body.get("gpu_layers", -1))
        threads = int(body.get("threads", 0))
        llama_server_exe = body.get("llama_server_exe") or None
        mmproj_path = body.get("mmproj_path") or None

        status = await asyncio.to_thread(
            engine.load_model,
            path,
            backend,
            context_size,
            gpu_layers,
            threads,
            llama_server_exe,
            mmproj_path,
        )
        return JSONResponse({"status": asdict(status)})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_unload(request: Request) -> JSONResponse:
    await asyncio.to_thread(engine.unload)
    return JSONResponse({"status": asdict(engine.get_status())})


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".webm"}


async def api_upload(request: Request) -> JSONResponse:
    """Parse uploaded image, audio, or text/PDF file into a chat attachment."""
    try:
        form = await request.form()
        files = form.getlist("files")
        if not files:
            return JSONResponse({"error": "No files uploaded."}, status_code=400)

        attachments: list[dict[str, Any]] = []
        for upload in files:
            filename = getattr(upload, "filename", "file") or "file"
            raw = await upload.read()
            ext = Path(filename).suffix.lower()
            mime = getattr(upload, "content_type", None) or mimetypes.guess_type(filename)[0] or "application/octet-stream"
            size_human = format_bytes(len(raw))

            if ext in IMAGE_EXTS or mime.startswith("image/"):
                attachments.append(
                    {
                        "kind": "image",
                        "name": filename,
                        "mime": mime,
                        "ext": ext.lstrip("."),
                        "size_human": size_human,
                        "data_base64": base64.b64encode(raw).decode("ascii"),
                    }
                )
            elif ext in AUDIO_EXTS or mime.startswith("audio/"):
                attachments.append(
                    {
                        "kind": "audio",
                        "name": filename,
                        "mime": mime,
                        "ext": ext.lstrip(".") or "wav",
                        "size_human": size_human,
                        "data_base64": base64.b64encode(raw).decode("ascii"),
                    }
                )
            elif ext == ".pdf":
                text = ""
                try:
                    from pypdf import PdfReader

                    reader = PdfReader(io.BytesIO(raw))
                    pages = [p.extract_text() or "" for p in reader.pages]
                    text = "\n\n".join(pages).strip()
                except Exception as exc:
                    text = f"[Could not extract PDF text: {exc}]"
                attachments.append(
                    {
                        "kind": "text",
                        "name": filename,
                        "mime": mime,
                        "ext": "pdf",
                        "size_human": size_human,
                        "text": text[:40000],
                    }
                )
            else:
                text = raw.decode("utf-8", errors="replace")[:40000]
                attachments.append(
                    {
                        "kind": "text",
                        "name": filename,
                        "mime": mime,
                        "ext": ext.lstrip("."),
                        "size_human": size_human,
                        "text": text,
                    }
                )

        return JSONResponse({"attachments": attachments})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


def _parse_params(raw: dict[str, Any]) -> GenerationParams:
    return GenerationParams(
        temperature=float(raw.get("temperature", 0.7)),
        top_p=float(raw.get("top_p", 0.9)),
        top_k=int(raw.get("top_k", 40)),
        repeat_penalty=float(raw.get("repeat_penalty", 1.1)),
        max_tokens=int(raw.get("max_tokens", 1024)),
        context_size=int(raw.get("context_size", 4096)),
        gpu_layers=int(raw.get("gpu_layers", -1)),
        threads=int(raw.get("threads", 0)),
        seed=int(raw.get("seed", -1)),
        thinking=bool(raw.get("thinking", True)),
        system_prompt=str(raw.get("system_prompt", "")),
    )


async def api_chat(request: Request) -> StreamingResponse:
    body = await request.json()
    messages = body.get("messages") or []
    params = _parse_params(body.get("params") or {})

    async def event_stream():
        try:
            async for ev in engine.stream_chat(messages, params):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


async def api_benchmark(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        prompts = body.get("prompts") or []
        if not prompts:
            return JSONResponse({"error": "Provide at least one test prompt."}, status_code=400)

        params = _parse_params(body.get("params") or {})
        results: list[dict[str, Any]] = []

        for item in prompts:
            name = str(item.get("name", "Test"))
            prompt_text = str(item.get("prompt", "")).strip()
            expected = str(item.get("expected", "")).strip()
            if not prompt_text:
                continue

            chunks: list[str] = []
            stats: dict[str, Any] = {}
            async for ev in engine.stream_chat(
                [{"role": "user", "content": prompt_text}], params
            ):
                if ev["type"] == "token":
                    chunks.append(ev["content"])
                elif ev["type"] == "done":
                    stats = ev["stats"]

            output_text = "".join(chunks)
            passed = None
            if expected:
                passed = expected.lower() in output_text.lower()

            results.append(
                {
                    "name": name,
                    "prompt": prompt_text,
                    "expected": expected,
                    "passed": passed,
                    "output": output_text,
                    "stats": stats,
                }
            )

        tps_values = [
            r["stats"]["tokens_per_sec"]
            for r in results
            if r.get("stats") and r["stats"].get("tokens_per_sec") is not None
        ]
        ttft_values = [
            r["stats"]["ttft_ms"]
            for r in results
            if r.get("stats") and r["stats"].get("ttft_ms") is not None
        ]

        summary = {
            "total_tests": len(results),
            "avg_tokens_per_sec": round(sum(tps_values) / len(tps_values), 2) if tps_values else 0,
            "avg_ttft_ms": round(sum(ttft_values) / len(ttft_values), 1) if ttft_values else 0,
        }
        return JSONResponse({"results": results, "summary": summary})
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    yield
    engine.unload()


def create_app() -> Starlette:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    routes = [
        Route("/", homepage, methods=["GET"]),
        Route("/api/status", api_status, methods=["GET"]),
        Route("/api/browse", api_browse, methods=["POST"]),
        Route("/api/inspect", api_inspect, methods=["POST"]),
        Route("/api/load", api_load, methods=["POST"]),
        Route("/api/unload", api_unload, methods=["POST"]),
        Route("/api/upload", api_upload, methods=["POST"]),
        Route("/api/chat", api_chat, methods=["POST"]),
        Route("/api/benchmark", api_benchmark, methods=["POST"]),
        Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"),
    ]
    return Starlette(
        debug=False,
        routes=routes,
        lifespan=lifespan,
    )


app = create_app()
