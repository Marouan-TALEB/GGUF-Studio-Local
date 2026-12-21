# GGUF Studio

A local web GUI for inspecting, running, and testing `.gguf` LLM files on Windows.

## Features
- Load any local `.gguf` file via file dialog or path input
- **Backends:**
  - Ollama (imports `.gguf` via a temporary Modelfile with streaming and parameter controls)
  - `llama-server` (`llama.cpp` executable or on `PATH`)
  - `llama-cpp-python` (detected automatically when installed)
- **GGUF Inspector:** Pure-Python binary parser reading architecture, quantization, tensor count, context length, layers, embedding size, RAM estimate, and chat template without loading the model into memory
- **Chat Playground:** Token streaming with `tok/s`, time-to-first-token (TTFT), token counts, parameter sliders, and JSON export
- **Benchmark Suite:** Run standardized or custom prompts with optional substring checks and exportable reports

## Structure
- `run.py` — entry point (starts the server and opens the browser)
- `app.py` — web backend and API endpoints
- `gguf_inspector.py` — `.gguf` metadata parser
- `llm_engine.py` — backend runtime wrapper
- `static/` — frontend (`index.html`, `app.js`, `styles.css`)
- `start.bat` — Windows launcher script

## Run
```powershell
python run.py
```
Open `http://127.0.0.1:7860` (opens automatically by default).
