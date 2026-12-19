(() => {
  const $ = (id) => document.getElementById(id);

  const DEFAULT_SETTINGS = {
    temperature: 0.7,
    max_tokens: 1024,
    system_prompt: "You are a helpful, concise AI assistant.",
    context_size: 4096,
    gpu_layers: -1,
    top_p: 0.9,
    repeat_penalty: 1.1,
    top_k: 40,
    threads: 0,
    seed: -1,
    thinking: true,
  };

  const state = {
    messages: [],
    pendingAttachments: [],
    abortController: null,
    thinking: true,
  };

  // --- Utilities ---
  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderSimpleMarkdown(text) {
    let escaped = escapeHtml(text);
    escaped = escaped.replace(/```[\w-]*\n?([\s\S]*?)```/g, (_, code) => {
      return `<pre><code>${code.trimEnd()}</code></pre>`;
    });
    escaped = escaped.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    escaped = escaped.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    return escaped;
  }

  // --- Quick Settings (persisted in localStorage) ---
  function loadSavedSettings() {
    let saved = { ...DEFAULT_SETTINGS };
    try {
      const raw = localStorage.getItem("gguf_studio_settings");
      if (raw) saved = { ...DEFAULT_SETTINGS, ...JSON.parse(raw) };
    } catch (_) {}

    $("param-temp").value = saved.temperature;
    $("val-temp").textContent = Number(saved.temperature).toFixed(2);
    $("param-max-tokens").value = saved.max_tokens;
    $("system-prompt").value = saved.system_prompt;
    $("param-ctx").value = saved.context_size;
    $("param-ngl").value = saved.gpu_layers;
    $("param-top-p").value = saved.top_p;
    $("val-top-p").textContent = Number(saved.top_p).toFixed(2);
    $("param-repeat").value = saved.repeat_penalty;
    $("val-repeat").textContent = Number(saved.repeat_penalty).toFixed(2);
    $("param-top-k").value = saved.top_k;
    $("param-threads").value = saved.threads;
    $("param-seed").value = saved.seed;
    state.thinking = Boolean(saved.thinking);
    updateThinkingButton();
  }

  function getParams() {
    const numOr = (val, fallback) => {
      const n = Number(val);
      return Number.isFinite(n) ? n : fallback;
    };
    return {
      temperature: numOr($("param-temp").value, 0.7),
      max_tokens: numOr($("param-max-tokens").value, 1024),
      system_prompt: $("system-prompt").value,
      context_size: numOr($("param-ctx").value, 4096),
      gpu_layers: numOr($("param-ngl").value, -1),
      top_p: numOr($("param-top-p").value, 0.9),
      repeat_penalty: numOr($("param-repeat").value, 1.1),
      top_k: numOr($("param-top-k").value, 40),
      threads: numOr($("param-threads").value, 0),
      seed: numOr($("param-seed").value, -1),
      thinking: state.thinking,
    };
  }

  function saveSettings() {
    localStorage.setItem("gguf_studio_settings", JSON.stringify(getParams()));
  }

  function updateThinkingButton() {
    const btn = $("btn-thinking");
    btn.classList.toggle("thinking-on", state.thinking);
    $("thinking-label").textContent = state.thinking ? "Thinking: On" : "Thinking: Off";
  }

  $("btn-thinking").addEventListener("click", () => {
    state.thinking = !state.thinking;
    updateThinkingButton();
    saveSettings();
  });

  $("param-temp").addEventListener("input", (e) => {
    $("val-temp").textContent = Number(e.target.value).toFixed(2);
    saveSettings();
  });
  $("param-top-p").addEventListener("input", (e) => {
    $("val-top-p").textContent = Number(e.target.value).toFixed(2);
    saveSettings();
  });
  $("param-repeat").addEventListener("input", (e) => {
    $("val-repeat").textContent = Number(e.target.value).toFixed(2);
    saveSettings();
  });

  [
    "param-max-tokens",
    "system-prompt",
    "param-ctx",
    "param-ngl",
    "param-top-k",
    "param-threads",
    "param-seed",
  ].forEach((id) => {
    $(id).addEventListener("change", saveSettings);
    $(id).addEventListener("input", saveSettings);
  });

  $("btn-reset-params").addEventListener("click", () => {
    localStorage.setItem("gguf_studio_settings", JSON.stringify(DEFAULT_SETTINGS));
    loadSavedSettings();
  });

  // --- Modals ---
  function openModal(id) {
    $(id).classList.remove("hidden");
  }
  function closeModal(id) {
    $(id).classList.add("hidden");
  }

  document.querySelectorAll("[data-close]").forEach((el) => {
    el.addEventListener("click", () => closeModal(el.dataset.close));
  });
  document.querySelectorAll(".modal-backdrop").forEach((bd) => {
    bd.addEventListener("click", (e) => {
      if (e.target === bd) closeModal(bd.id);
    });
  });

  $("btn-open-model").addEventListener("click", () => openModal("modal-model"));
  $("btn-open-settings").addEventListener("click", () => openModal("modal-settings"));
  $("btn-open-info").addEventListener("click", async () => {
    openModal("modal-info");
    const path = $("model-path").value.trim();
    if (path) await inspectModel(path);
  });

  // --- Recent Models ---
  function saveRecent(path) {
    if (!path) return;
    const key = "gguf_studio_recent";
    let list = JSON.parse(localStorage.getItem(key) || "[]");
    list = [path, ...list.filter((p) => p !== path)].slice(0, 5);
    localStorage.setItem(key, JSON.stringify(list));
    renderRecent();
  }

  function renderRecent() {
    const list = JSON.parse(localStorage.getItem("gguf_studio_recent") || "[]");
    const box = $("recent-container");
    if (!list.length) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    box.innerHTML = "";
    list.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "recent-chip";
      btn.title = p;
      btn.textContent = p.split(/[\\/]/).pop();
      btn.onclick = () => {
        $("model-path").value = p;
      };
      box.appendChild(btn);
    });
  }

  // --- Backend Status & Model Load ---
  function setTopStatus(text, cls, msg = "", isError = false) {
    const pill = $("top-status-pill");
    pill.textContent = text;
    pill.className = `status-pill ${cls}`;
    const msgEl = $("load-status-msg");
    msgEl.textContent = msg;
    msgEl.className = isError ? "status-msg error" : "status-msg";
  }

  async function refreshStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      const b = data.backends;
      const s = data.status;

      const selected = $("backend-select").value;
      $("llama-server-exe-row").classList.toggle("hidden", selected !== "llama_server");
      $("mmproj-row").classList.toggle("hidden", selected !== "llama_server");

      if (selected === "ollama") {
        $("backend-hint").textContent = b.ollama_installed
          ? b.ollama_running
            ? "Ollama is running."
            : "Ollama installed (starts automatically on load)."
          : "Ollama not found on PATH.";
      } else if (selected === "llama_server") {
        $("backend-hint").textContent = b.llama_server_installed
          ? `Found: ${b.llama_server_exe}`
          : "llama-server.exe not on PATH.";
      } else {
        $("backend-hint").textContent = b.llama_cpp_installed
          ? "llama-cpp-python available."
          : "llama-cpp-python not installed.";
      }

      if (s.ready) {
        const shortName = s.model_path ? s.model_path.split(/[\\/]/).pop() : s.model_id;
        $("model-btn-label").textContent = shortName || "Loaded";
        setTopStatus(shortName || "Ready", "status-ready", s.detail);
        $("btn-unload").classList.remove("hidden");
      } else {
        $("model-btn-label").textContent = "Select .gguf model";
        setTopStatus("No model loaded", "status-idle", s.detail);
        $("btn-unload").classList.add("hidden");
      }
    } catch (err) {
      setTopStatus("Offline", "status-error", String(err), true);
    }
  }

  $("backend-select").addEventListener("change", refreshStatus);

  $("btn-browse").addEventListener("click", async () => {
    const res = await fetch("/api/browse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "gguf" }),
    });
    const data = await res.json();
    if (data.path) {
      $("model-path").value = data.path;
      saveRecent(data.path);
    }
  });

  $("btn-browse-exe").addEventListener("click", async () => {
    const res = await fetch("/api/browse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "exe" }),
    });
    const data = await res.json();
    if (data.path) $("llama-server-exe").value = data.path;
  });

  $("btn-browse-mmproj").addEventListener("click", async () => {
    const res = await fetch("/api/browse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "gguf" }),
    });
    const data = await res.json();
    if (data.path) $("mmproj-path").value = data.path;
  });

  $("btn-load").addEventListener("click", async () => {
    const path = $("model-path").value.trim();
    if (!path) {
      setTopStatus("Error", "status-error", "Please select a .gguf file first.", true);
      return;
    }
    setTopStatus("Loading...", "status-loading", "Loading model (first Ollama import may take a moment)...");
    $("btn-load").disabled = true;

    try {
      const p = getParams();
      const res = await fetch("/api/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          path,
          backend: $("backend-select").value,
          context_size: p.context_size,
          gpu_layers: p.gpu_layers,
          threads: p.threads,
          llama_server_exe: $("llama-server-exe").value.trim() || null,
          mmproj_path: $("mmproj-path").value.trim() || null,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to load model");
      saveRecent(path);
      await refreshStatus();
      closeModal("modal-model");
    } catch (err) {
      setTopStatus("Error", "status-error", err.message, true);
    } finally {
      $("btn-load").disabled = false;
    }
  });

  $("btn-unload").addEventListener("click", async () => {
    await fetch("/api/unload", { method: "POST" });
    await refreshStatus();
  });

  // --- Model Info Inspector ---
  async function inspectModel(path) {
    try {
      const res = await fetch("/api/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Inspect failed");

      $("inspector-empty").classList.add("hidden");
      $("inspector-body").classList.remove("hidden");

      const s = data.summary;
      const cards = [
        ["Architecture", s.architecture],
        ["Quantization", s.quantization],
        ["File Size", s.file_size_human],
        ["Est. RAM", `${s.estimated_min_ram_gb} GB`],
        ["Context", s.context_length ?? "—"],
        ["Layers", s.block_count ?? "—"],
      ];
      $("inspector-cards").innerHTML = cards
        .map(
          ([label, val]) => `
          <div class="stat-card">
            <div class="stat-label">${escapeHtml(String(label))}</div>
            <div class="stat-val">${escapeHtml(String(val))}</div>
          </div>`
        )
        .join("");

      if (s.chat_template) {
        $("chat-template-box").classList.remove("hidden");
        $("chat-template-pre").textContent = s.chat_template;
      } else {
        $("chat-template-box").classList.add("hidden");
      }

      const tbody = $("kv-tbody");
      tbody.innerHTML = "";
      Object.entries(data.metadata).forEach(([k, v]) => {
        const tr = document.createElement("tr");
        const tdK = document.createElement("td");
        tdK.textContent = k;
        const tdV = document.createElement("td");
        tdV.textContent = typeof v === "object" ? JSON.stringify(v) : String(v);
        tr.appendChild(tdK);
        tr.appendChild(tdV);
        tbody.appendChild(tr);
      });
    } catch (_) {}
  }

  // --- Multimodal Attachments ---
  async function uploadFiles(fileList) {
    if (!fileList || !fileList.length) return;
    const fd = new FormData();
    for (const f of fileList) fd.append("files", f);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      state.pendingAttachments.push(...(data.attachments || []));
      renderAttachmentStrip();
    } catch (err) {
      alert(`Attachment error: ${err.message}`);
    }
  }

  function renderAttachmentStrip() {
    const strip = $("attachment-strip");
    if (!state.pendingAttachments.length) {
      strip.classList.add("hidden");
      strip.innerHTML = "";
      return;
    }
    strip.classList.remove("hidden");
    strip.innerHTML = "";
    state.pendingAttachments.forEach((att, idx) => {
      const chip = document.createElement("div");
      chip.className = "att-chip";
      if (att.kind === "image") {
        const img = document.createElement("img");
        img.className = "att-thumb";
        img.src = `data:${att.mime};base64,${att.data_base64}`;
        chip.appendChild(img);
      } else {
        const icon = document.createElement("span");
        icon.textContent = att.kind === "audio" ? "Audio:" : "File:";
        icon.className = "mono muted";
        chip.appendChild(icon);
      }
      const name = document.createElement("span");
      name.className = "att-name";
      name.textContent = att.name;
      chip.appendChild(name);

      const rm = document.createElement("button");
      rm.type = "button";
      rm.className = "att-remove";
      rm.textContent = "×";
      rm.onclick = () => {
        state.pendingAttachments.splice(idx, 1);
        renderAttachmentStrip();
      };
      chip.appendChild(rm);
      strip.appendChild(chip);
    });
  }

  $("btn-attach").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", (e) => {
    uploadFiles(e.target.files);
    e.target.value = "";
  });

  const chatArea = $("chat-area");
  const dropOverlay = $("drop-overlay");
  chatArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropOverlay.classList.remove("hidden");
  });
  chatArea.addEventListener("dragleave", (e) => {
    if (!chatArea.contains(e.relatedTarget)) dropOverlay.classList.add("hidden");
  });
  chatArea.addEventListener("drop", (e) => {
    e.preventDefault();
    dropOverlay.classList.add("hidden");
    if (e.dataTransfer?.files?.length) uploadFiles(e.dataTransfer.files);
  });

  $("chat-input").addEventListener("paste", (e) => {
    const items = e.clipboardData?.items || [];
    const files = [];
    for (const item of items) {
      if (item.kind === "file") {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length) uploadFiles(files);
  });

  // --- Chat ---
  function showChatMode() {
    $("welcome-screen").classList.add("hidden");
    $("chat-messages").classList.remove("hidden");
  }

  function resetToWelcome() {
    state.messages = [];
    state.pendingAttachments = [];
    renderAttachmentStrip();
    $("chat-messages").innerHTML = "";
    $("chat-messages").classList.add("hidden");
    $("welcome-screen").classList.remove("hidden");
  }

  $("btn-new-chat").addEventListener("click", resetToWelcome);

  function appendMessage(role, content = "", attachments = []) {
    showChatMode();
    const wrap = document.createElement("div");
    wrap.className = `msg msg-${role}`;

    if (attachments && attachments.length) {
      const attBox = document.createElement("div");
      attBox.className = "msg-attachments";
      attachments.forEach((att) => {
        if (att.kind === "image") {
          const img = document.createElement("img");
          img.className = "msg-att-img";
          img.src = `data:${att.mime};base64,${att.data_base64}`;
          attBox.appendChild(img);
        } else if (att.kind === "audio") {
          const audio = document.createElement("audio");
          audio.className = "msg-att-audio";
          audio.controls = true;
          audio.src = `data:${att.mime};base64,${att.data_base64}`;
          attBox.appendChild(audio);
        } else {
          const pill = document.createElement("span");
          pill.className = "msg-att-file";
          pill.textContent = `${att.name} (${att.size_human})`;
          attBox.appendChild(pill);
        }
      });
      wrap.appendChild(attBox);
    }

    const thinkBox = document.createElement("details");
    thinkBox.className = "think-box hidden";
    thinkBox.innerHTML = `<summary>Thought process</summary><div class="think-content"></div>`;
    wrap.appendChild(thinkBox);

    const body = document.createElement("div");
    body.className = "msg-body";
    body.innerHTML = renderSimpleMarkdown(content);
    wrap.appendChild(body);

    const telem = document.createElement("div");
    telem.className = "telemetry hidden";
    wrap.appendChild(telem);

    $("chat-messages").appendChild(wrap);
    chatArea.scrollTop = chatArea.scrollHeight;
    return { wrap, thinkBox, thinkContent: thinkBox.querySelector(".think-content"), body, telem };
  }

  function formatStats(stats) {
    const parts = [];
    if (stats.tokens_per_sec != null) parts.push(`${stats.tokens_per_sec} tok/s`);
    if (stats.ttft_ms != null) parts.push(`${stats.ttft_ms} ms TTFT`);
    if (stats.completion_tokens != null) parts.push(`${stats.completion_tokens} tokens`);
    return parts.join(" · ");
  }

  function splitThinkTags(rawText, existingThinking) {
    let thinking = existingThinking;
    let answer = rawText;
    const match = rawText.match(/<think>([\s\S]*?)(?:<\/think>|$)/);
    if (match) {
      thinking = match[1].trim();
      answer = rawText.replace(/<think>[\s\S]*?(?:<\/think>|$)/, "").trimStart();
    }
    return { thinking, answer };
  }

  async function sendChat(text) {
    const attachments = [...state.pendingAttachments];
    if (!text.trim() && !attachments.length) return;

    state.pendingAttachments = [];
    renderAttachmentStrip();

    state.messages.push({ role: "user", content: text, attachments });
    appendMessage("user", text, attachments);

    const ui = appendMessage("assistant", "...");
    let accumulated = "";
    let accumulatedThinking = "";

    state.abortController = new AbortController();
    $("btn-send").classList.add("hidden");
    $("btn-stop").classList.remove("hidden");

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: state.messages,
          params: getParams(),
        }),
        signal: state.abortController.signal,
      });

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n\n");
        buffer = lines.pop() || "";

        for (const chunk of lines) {
          if (!chunk.startsWith("data: ")) continue;
          const ev = JSON.parse(chunk.slice(6));
          if (ev.type === "thinking") {
            accumulatedThinking += ev.content;
            ui.thinkBox.classList.remove("hidden");
            ui.thinkContent.textContent = accumulatedThinking;
          } else if (ev.type === "token") {
            accumulated += ev.content;
            const parsed = splitThinkTags(accumulated, accumulatedThinking);
            if (parsed.thinking) {
              ui.thinkBox.classList.remove("hidden");
              ui.thinkContent.textContent = parsed.thinking;
            }
            ui.body.innerHTML = renderSimpleMarkdown(parsed.answer || "...");
            chatArea.scrollTop = chatArea.scrollHeight;
          } else if (ev.type === "done") {
            ui.telem.classList.remove("hidden");
            ui.telem.textContent = formatStats(ev.stats);
          } else if (ev.type === "error") {
            accumulated += `\n\n**Error:** ${ev.error}`;
            ui.body.innerHTML = renderSimpleMarkdown(accumulated);
          }
        }
      }
      if (accumulated) {
        const parsed = splitThinkTags(accumulated, accumulatedThinking);
        state.messages.push({ role: "assistant", content: parsed.answer || accumulated });
      }
    } catch (err) {
      if (err.name === "AbortError") {
        if (accumulated) state.messages.push({ role: "assistant", content: accumulated });
      } else {
        ui.body.innerHTML = renderSimpleMarkdown(`**Error:** ${err.message}`);
      }
    } finally {
      state.abortController = null;
      $("btn-stop").classList.add("hidden");
      $("btn-send").classList.remove("hidden");
    }
  }

  $("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("chat-input");
    const text = input.value;
    if (!text.trim() && !state.pendingAttachments.length) return;
    input.value = "";
    $("btn-send").classList.remove("active");
    sendChat(text);
  });

  $("chat-input").addEventListener("input", (e) => {
    $("btn-send").classList.toggle("active", Boolean(e.target.value.trim()));
  });

  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });

  $("btn-stop").addEventListener("click", () => {
    if (state.abortController) state.abortController.abort();
  });

  document.querySelectorAll(".starter-card").forEach((card) => {
    card.addEventListener("click", () => {
      const prompt = card.dataset.prompt || "";
      if (prompt) sendChat(prompt);
    });
  });

  // Init
  loadSavedSettings();
  renderRecent();
  refreshStatus();
})();
