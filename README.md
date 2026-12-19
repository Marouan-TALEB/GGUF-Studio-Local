# GGUF Studio

A local GUI for inspecting, running, and testing any `.gguf` LLM file.

## Features
- **Any `.gguf` File**: Browse via native Windows file dialog or paste a path.
- **Multi-Backend Runtime**:
  - **Ollama** (pre-installed): Automatically imports any `.gguf` file via a temporary Modelfile and runs it with streaming and full parameter control.
  - **llama-server** (`llama.cpp`): Point to `llama-server.exe` (or put it on `PATH`) to run `.gguf` files directly.
  - **llama-cpp-python**: Supported automatically if installed in your Python environment.
- **GGUF Binary Inspector**: Pure-Python parser that reads architecture, quantization, tensor count, context length, layers, embedding size, RAM estimate, and chat template without loading the model into memory.
- **Chat Playground**: Real-time token streaming with `tok/s`, time-to-first-token (TTFT), token counts, parameter sliders, and JSON export.
- **Automated Test & Benchmark Suite**: Run standardized or custom prompts with optional pass/fail substring checks and exportable benchmark reports.

## Quick Start

```powershell
python run.py
```

Then open `http://127.0.0.1:7860` (opens automatically by default).
