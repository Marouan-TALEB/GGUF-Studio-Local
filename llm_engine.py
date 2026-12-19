"""Unified GGUF LLM runtime engine supporting Ollama, llama-server, and llama-cpp-python."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import httpx


@dataclass
class GenerationParams:
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1
    max_tokens: int = 1024
    context_size: int = 4096
    gpu_layers: int = -1
    threads: int = 0
    seed: int = -1
    thinking: bool = True
    system_prompt: str = "You are a helpful, concise AI assistant."


@dataclass
class EngineStatus:
    backend: str  # "ollama" | "llama_server" | "llama_cpp"
    ready: bool
    model_path: str | None = None
    model_id: str | None = None
    detail: str = ""
    llama_server_path: str | None = None
    ollama_available: bool = False
    llama_cpp_available: bool = False


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def detect_backends(custom_llama_server: str | None = None) -> dict[str, Any]:
    """Detect available GGUF execution backends on this machine."""
    ollama_exe = shutil.which("ollama")
    ollama_running = False
    if ollama_exe:
        try:
            r = httpx.get("http://127.0.0.1:11434/api/tags", timeout=1.5)
            ollama_running = r.status_code == 200
        except Exception:
            ollama_running = False

    llama_server_exe = None
    if custom_llama_server and Path(custom_llama_server).is_file():
        llama_server_exe = str(Path(custom_llama_server).resolve())
    else:
        local_bin = Path(__file__).resolve().parent / "bin"
        if local_bin.is_dir():
            for found_local in local_bin.rglob("llama-server.exe"):
                llama_server_exe = str(found_local.resolve())
                break
        if not llama_server_exe:
            for candidate in ("llama-server", "llama-server.exe", "server.exe"):
                found = shutil.which(candidate)
                if found:
                    llama_server_exe = found
                    break

    llama_cpp_ok = False
    try:
        import llama_cpp  # noqa: F401
        llama_cpp_ok = True
    except ImportError:
        llama_cpp_ok = False

    return {
        "ollama_installed": bool(ollama_exe),
        "ollama_exe": ollama_exe,
        "ollama_running": ollama_running,
        "llama_server_installed": bool(llama_server_exe),
        "llama_server_exe": llama_server_exe,
        "llama_cpp_installed": llama_cpp_ok,
    }


def _gguf_tag_for_path(gguf_path: Path) -> str:
    """Create a deterministic, valid Ollama model tag for a local .gguf file."""
    stem = "".join(c.lower() if c.isalnum() else "-" for c in gguf_path.stem).strip("-")
    stem = stem[:32] or "model"
    digest = hashlib.sha1(str(gguf_path.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"gguf-{stem}-{digest}:latest"


class UnifiedLLMEngine:
    """Manages loading a .gguf file on the chosen backend and streaming responses."""

    def __init__(self) -> None:
        self.backend: str = "ollama"
        self.model_path: Path | None = None
        self.ollama_tag: str | None = None
        self.ollama_base_url: str = "http://127.0.0.1:11434"
        self.llama_server_exe: str | None = None
        self.llama_server_proc: subprocess.Popen[bytes] | None = None
        self.llama_server_port: int | None = None
        self.llama_cpp_model: Any = None
        self.loaded_ctx: int = 4096
        self.loaded_gpu_layers: int = -1

    def get_status(self) -> EngineStatus:
        info = detect_backends(self.llama_server_exe)
        ready = False
        model_id = None
        detail = "No model loaded"

        if self.backend == "ollama":
            ready = bool(self.ollama_tag and info["ollama_running"])
            model_id = self.ollama_tag
            if not info["ollama_installed"]:
                detail = "Ollama is not installed"
            elif not info["ollama_running"]:
                detail = "Ollama daemon is not running (will auto-start on load)"
            elif self.ollama_tag:
                detail = f"Loaded in Ollama as {self.ollama_tag}"
            else:
                detail = "Ollama ready — select a .gguf file to load"
        elif self.backend == "llama_server":
            alive = self.llama_server_proc is not None and self.llama_server_proc.poll() is None
            ready = alive
            model_id = self.model_path.name if self.model_path else None
            if not info["llama_server_installed"]:
                detail = "llama-server.exe not found on PATH"
            elif alive:
                detail = f"llama-server running on port {self.llama_server_port}"
            else:
                detail = "llama-server ready — select a .gguf file to start"
        elif self.backend == "llama_cpp":
            ready = self.llama_cpp_model is not None
            model_id = self.model_path.name if self.model_path else None
            detail = "Loaded in llama-cpp-python" if ready else "llama-cpp-python not loaded"

        return EngineStatus(
            backend=self.backend,
            ready=ready,
            model_path=str(self.model_path) if self.model_path else None,
            model_id=model_id,
            detail=detail,
            llama_server_path=info["llama_server_exe"],
            ollama_available=info["ollama_installed"],
            llama_cpp_available=info["llama_cpp_installed"],
        )

    def unload(self) -> None:
        if self.llama_server_proc is not None:
            try:
                self.llama_server_proc.terminate()
                self.llama_server_proc.wait(timeout=5)
            except Exception:
                try:
                    self.llama_server_proc.kill()
                except Exception:
                    pass
            self.llama_server_proc = None
            self.llama_server_port = None
        self.llama_cpp_model = None
        self.ollama_tag = None

    def _ensure_ollama_running(self) -> None:
        info = detect_backends()
        if not info["ollama_installed"]:
            raise RuntimeError("Ollama is not installed or not on PATH.")
        if info["ollama_running"]:
            return

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
        subprocess.Popen(
            [info["ollama_exe"], "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        for _ in range(30):
            time.sleep(0.5)
            try:
                r = httpx.get(f"{self.ollama_base_url}/api/tags", timeout=1.5)
                if r.status_code == 200:
                    return
            except Exception:
                pass
        raise RuntimeError("Timed out waiting for Ollama daemon to start.")

    def load_model(
        self,
        gguf_path: str | Path,
        backend: str = "ollama",
        context_size: int = 4096,
        gpu_layers: int = -1,
        threads: int = 0,
        llama_server_exe: str | None = None,
        mmproj_path: str | Path | None = None,
    ) -> EngineStatus:
        path = Path(gguf_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"GGUF file not found: {path}")

        self.unload()
        self.backend = backend
        self.model_path = path
        self.loaded_ctx = context_size
        self.loaded_gpu_layers = gpu_layers
        if llama_server_exe:
            self.llama_server_exe = llama_server_exe

        if backend == "ollama":
            self._load_ollama(path)
        elif backend == "llama_server":
            self._load_llama_server(path, context_size, gpu_layers, threads, mmproj_path)
        elif backend == "llama_cpp":
            self._load_llama_cpp(path, context_size, gpu_layers, threads)
        else:
            raise ValueError(f"Unknown backend: {backend}")

        return self.get_status()

    def _load_ollama(self, path: Path) -> None:
        self._ensure_ollama_running()
        tag = _gguf_tag_for_path(path)
        ollama_exe = shutil.which("ollama") or "ollama"

        # Check if this tag already exists
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".Modelfile", delete=False, encoding="utf-8"
        ) as mf:
            # Use forward slashes or escaped path for Modelfile FROM
            safe_path = str(path).replace("\\", "/")
            mf.write(f'FROM "{safe_path}"\n')
            mf_path = mf.name

        try:
            proc = subprocess.run(
                [ollama_exe, "create", tag, "-f", mf_path],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if proc.returncode != 0:
                err = proc.stderr.strip() or proc.stdout.strip()
                raise RuntimeError(f"ollama create failed: {err}")
        finally:
            try:
                os.unlink(mf_path)
            except OSError:
                pass

        self.ollama_tag = tag

    def _load_llama_server(
        self,
        path: Path,
        context_size: int,
        gpu_layers: int,
        threads: int,
        mmproj_path: str | Path | None = None,
    ) -> None:
        info = detect_backends(self.llama_server_exe)
        exe = info["llama_server_exe"]
        if not exe:
            raise RuntimeError(
                "llama-server executable not found. Provide its path or use the Ollama backend."
            )

        port = find_free_port()
        cmd = [
            exe,
            "-m",
            str(path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(context_size),
            "-ngl",
            str(gpu_layers),
        ]
        if mmproj_path:
            mp = Path(mmproj_path).resolve()
            if mp.is_file():
                cmd.extend(["--mmproj", str(mp)])
        if threads > 0:
            cmd.extend(["-t", str(threads)])

        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.llama_server_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        self.llama_server_port = port

        health_url = f"http://127.0.0.1:{port}/health"
        for _ in range(120):
            if self.llama_server_proc.poll() is not None:
                out = ""
                if self.llama_server_proc.stdout:
                    out = self.llama_server_proc.stdout.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"llama-server exited early:\n{out[-1500:]}")
            try:
                r = httpx.get(health_url, timeout=1.0)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.5)

        self.unload()
        raise RuntimeError("Timed out waiting for llama-server to become healthy.")

    def _load_llama_cpp(
        self, path: Path, context_size: int, gpu_layers: int, threads: int
    ) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python is not installed in this Python environment."
            ) from exc

        kwargs: dict[str, Any] = {
            "model_path": str(path),
            "n_ctx": context_size,
            "n_gpu_layers": gpu_layers,
            "verbose": False,
        }
        if threads > 0:
            kwargs["n_threads"] = threads
        self.llama_cpp_model = Llama(**kwargs)

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        params: GenerationParams,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield token events and a final stats event."""
        if self.backend == "ollama":
            async for ev in self._stream_ollama(messages, params):
                yield ev
        elif self.backend == "llama_server":
            async for ev in self._stream_llama_server(messages, params):
                yield ev
        elif self.backend == "llama_cpp":
            async for ev in self._stream_llama_cpp(messages, params):
                yield ev
        else:
            raise RuntimeError(f"Unsupported backend: {self.backend}")

    @staticmethod
    def _format_messages_ollama(
        messages: list[dict[str, Any]], system_prompt: str
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if system_prompt.strip():
            out.append({"role": "system", "content": system_prompt.strip()})

        for msg in messages:
            text_parts = [msg.get("content", "")]
            images: list[str] = []
            for att in msg.get("attachments") or []:
                kind = att.get("kind")
                if kind == "image" and att.get("data_base64"):
                    images.append(att["data_base64"])
                elif kind == "text" and att.get("text"):
                    text_parts.append(
                        f"\n[Attached file: {att.get('name', 'file')}]\n{att['text']}"
                    )
                elif kind == "audio":
                    text_parts.append(
                        f"\n[Attached audio: {att.get('name', 'audio')} ({att.get('mime', '')})]"
                    )

            entry: dict[str, Any] = {
                "role": msg["role"],
                "content": "\n".join(p for p in text_parts if p).strip(),
            }
            if images:
                entry["images"] = images
            out.append(entry)
        return out

    @staticmethod
    def _format_messages_openai(
        messages: list[dict[str, Any]], system_prompt: str
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if system_prompt.strip():
            out.append({"role": "system", "content": system_prompt.strip()})

        for msg in messages:
            attachments = msg.get("attachments") or []
            has_media = any(a.get("kind") in ("image", "audio") for a in attachments)
            text_parts = [msg.get("content", "")]
            for att in attachments:
                if att.get("kind") == "text" and att.get("text"):
                    text_parts.append(
                        f"\n[Attached file: {att.get('name', 'file')}]\n{att['text']}"
                    )
            combined_text = "\n".join(p for p in text_parts if p).strip()

            if not has_media:
                out.append({"role": msg["role"], "content": combined_text})
                continue

            content_blocks: list[dict[str, Any]] = []
            if combined_text:
                content_blocks.append({"type": "text", "text": combined_text})
            for att in attachments:
                kind = att.get("kind")
                b64 = att.get("data_base64", "")
                if kind == "image" and b64:
                    mime = att.get("mime") or "image/png"
                    content_blocks.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"},
                        }
                    )
                elif kind == "audio" and b64:
                    ext = (att.get("ext") or "wav").lstrip(".")
                    content_blocks.append(
                        {
                            "type": "input_audio",
                            "input_audio": {"data": b64, "format": ext},
                        }
                    )
            out.append({"role": msg["role"], "content": content_blocks})
        return out

    async def _stream_ollama(
        self, messages: list[dict[str, Any]], params: GenerationParams
    ) -> AsyncIterator[dict[str, Any]]:
        if not self.ollama_tag:
            raise RuntimeError("No model loaded in Ollama.")

        full_messages = self._format_messages_ollama(messages, params.system_prompt)

        options: dict[str, Any] = {
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "repeat_penalty": params.repeat_penalty,
            "num_predict": params.max_tokens,
            "num_ctx": params.context_size,
        }
        if params.gpu_layers >= 0:
            options["num_gpu"] = params.gpu_layers
        if params.threads > 0:
            options["num_thread"] = params.threads
        if params.seed >= 0:
            options["seed"] = params.seed

        payload = {
            "model": self.ollama_tag,
            "messages": full_messages,
            "stream": True,
            "think": params.thinking,
            "options": options,
        }

        t0 = time.perf_counter()
        first_token_time: float | None = None
        token_chunks = 0

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST", f"{self.ollama_base_url}/api/chat", json=payload
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"Ollama error {resp.status_code}: {body.decode('utf-8', errors='replace')}"
                    )

                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    msg = data.get("message") or {}
                    thinking_chunk = msg.get("thinking", "")
                    if thinking_chunk:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        token_chunks += 1
                        yield {"type": "thinking", "content": thinking_chunk}
                    content = msg.get("content", "")
                    if content:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        token_chunks += 1
                        yield {"type": "token", "content": content}

                    if data.get("done"):
                        total_s = max(time.perf_counter() - t0, 1e-6)
                        eval_count = data.get("eval_count") or token_chunks
                        eval_ns = data.get("eval_duration") or 0
                        prompt_eval_count = data.get("prompt_eval_count") or 0
                        tps = (
                            (eval_count / (eval_ns / 1e9))
                            if eval_ns > 0
                            else (eval_count / total_s)
                        )
                        ttft_ms = (
                            round((first_token_time - t0) * 1000, 1)
                            if first_token_time is not None
                            else round(total_s * 1000, 1)
                        )
                        yield {
                            "type": "done",
                            "stats": {
                                "prompt_tokens": prompt_eval_count,
                                "completion_tokens": eval_count,
                                "tokens_per_sec": round(tps, 2),
                                "ttft_ms": ttft_ms,
                                "total_time_s": round(total_s, 2),
                            },
                        }

    async def _stream_llama_server(
        self, messages: list[dict[str, Any]], params: GenerationParams
    ) -> AsyncIterator[dict[str, Any]]:
        if not self.llama_server_port:
            raise RuntimeError("llama-server is not running.")

        full_messages = self._format_messages_openai(messages, params.system_prompt)

        payload: dict[str, Any] = {
            "messages": full_messages,
            "stream": True,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "repeat_penalty": params.repeat_penalty,
            "max_tokens": params.max_tokens,
            "chat_template_kwargs": {"enable_thinking": params.thinking},
        }
        if params.seed >= 0:
            payload["seed"] = params.seed

        t0 = time.perf_counter()
        first_token_time: float | None = None
        token_count = 0

        url = f"http://127.0.0.1:{self.llama_server_port}/v1/chat/completions"
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"llama-server error {resp.status_code}: {body.decode('utf-8', errors='replace')}"
                    )
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        break
                    chunk = json.loads(raw)
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content") or ""
                        if content:
                            if first_token_time is None:
                                first_token_time = time.perf_counter()
                            token_count += 1
                            yield {"type": "token", "content": content}

        total_s = max(time.perf_counter() - t0, 1e-6)
        gen_s = max(
            total_s - ((first_token_time - t0) if first_token_time else 0.0), 1e-6
        )
        yield {
            "type": "done",
            "stats": {
                "prompt_tokens": None,
                "completion_tokens": token_count,
                "tokens_per_sec": round(token_count / gen_s, 2),
                "ttft_ms": round(((first_token_time - t0) if first_token_time else total_s) * 1000, 1),
                "total_time_s": round(total_s, 2),
            },
        }

    async def _stream_llama_cpp(
        self, messages: list[dict[str, Any]], params: GenerationParams
    ) -> AsyncIterator[dict[str, Any]]:
        if self.llama_cpp_model is None:
            raise RuntimeError("No model loaded in llama-cpp-python.")

        full_messages = self._format_messages_openai(messages, params.system_prompt)

        t0 = time.perf_counter()
        first_token_time: float | None = None
        token_count = 0

        stream = self.llama_cpp_model.create_chat_completion(
            messages=full_messages,
            temperature=params.temperature,
            top_p=params.top_p,
            top_k=params.top_k,
            repeat_penalty=params.repeat_penalty,
            max_tokens=params.max_tokens,
            seed=params.seed if params.seed >= 0 else None,
            stream=True,
        )
        for chunk in stream:
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or ""
                if content:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    token_count += 1
                    yield {"type": "token", "content": content}

        total_s = max(time.perf_counter() - t0, 1e-6)
        gen_s = max(
            total_s - ((first_token_time - t0) if first_token_time else 0.0), 1e-6
        )
        yield {
            "type": "done",
            "stats": {
                "prompt_tokens": None,
                "completion_tokens": token_count,
                "tokens_per_sec": round(token_count / gen_s, 2),
                "ttft_ms": round(((first_token_time - t0) if first_token_time else total_s) * 1000, 1),
                "total_time_s": round(total_s, 2),
            },
        }
