"""Companion web dashboard and JSON REST API for the Voice-Activated Personal Assistant."""

from __future__ import annotations

import json
import logging
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from assistant.core import PersonalAssistant

logger = logging.getLogger(__name__)

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Nova Voice Assistant Dashboard</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #141b31;
      --panel-2: #1b2442;
      --text: #eef2ff;
      --muted: #94a3b8;
      --accent: #6366f1;
      --accent-2: #22d3ee;
      --danger: #ef4444;
      --ok: #10b981;
      --border: #263154;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: radial-gradient(circle at top right, #182246, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 16px 24px;
      border-bottom: 1px solid var(--border);
      background: rgba(11, 16, 32, 0.85);
      backdrop-filter: blur(8px);
      position: sticky;
      top: 0;
      z-index: 10;
    }
    .brand { display: flex; align-items: center; gap: 12px; font-weight: 700; font-size: 1.2rem; }
    .dot {
      width: 12px; height: 12px; border-radius: 50%;
      background: var(--ok); box-shadow: 0 0 12px var(--ok);
    }
    .dot.listening { background: var(--accent-2); box-shadow: 0 0 14px var(--accent-2); }
    .dot.speaking { background: var(--accent); box-shadow: 0 0 14px var(--accent); }
    .dot.thinking { background: #f59e0b; box-shadow: 0 0 14px #f59e0b; }
    .meta { display: flex; gap: 10px; font-size: 0.85rem; color: var(--muted); flex-wrap: wrap; }
    .pill {
      padding: 4px 10px; border-radius: 999px;
      background: var(--panel-2); border: 1px solid var(--border);
    }
    main {
      max-width: 1200px; margin: 20px auto; padding: 0 20px;
      display: grid; grid-template-columns: 1.4fr 1fr; gap: 20px;
    }
    @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 14px; padding: 16px; display: flex; flex-direction: column; gap: 12px;
    }
    .card h2 { margin: 0; font-size: 1rem; color: var(--accent-2); letter-spacing: 0.02em; }
    .chat-log {
      height: 360px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px;
      padding: 10px; background: var(--bg); border-radius: 10px; border: 1px solid var(--border);
    }
    .msg { padding: 10px 12px; border-radius: 10px; max-width: 85%; line-height: 1.4; font-size: 0.94rem; }
    .msg.user { align-self: flex-end; background: var(--accent); color: white; }
    .msg.assistant { align-self: flex-start; background: var(--panel-2); border: 1px solid var(--border); }
    .msg small { display: block; opacity: 0.7; font-size: 0.75rem; margin-top: 4px; }
    .controls { display: flex; gap: 8px; flex-wrap: wrap; }
    input[type="text"] {
      flex: 1; min-width: 200px; padding: 10px 14px; border-radius: 10px;
      border: 1px solid var(--border); background: var(--bg); color: var(--text); font-size: 0.95rem;
    }
    button {
      padding: 9px 14px; border-radius: 10px; border: 1px solid var(--border);
      background: var(--panel-2); color: var(--text); cursor: pointer; font-weight: 600;
      transition: background 0.15s, transform 0.05s;
    }
    button:hover { background: #26335c; }
    button.primary { background: var(--accent); border-color: var(--accent); }
    button.primary:hover { background: #4f46e5; }
    button.danger { background: rgba(239, 68, 68, 0.18); border-color: var(--danger); color: #fecaca; }
    .quick { display: flex; gap: 8px; flex-wrap: wrap; }
    .quick button { font-size: 0.82rem; padding: 6px 10px; }
    ul.items { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 8px; }
    ul.items li {
      display: flex; justify-content: space-between; align-items: center; gap: 8px;
      padding: 8px 10px; background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
      font-size: 0.9rem;
    }
    .empty { color: var(--muted); font-size: 0.88rem; }
    .stack { display: flex; flex-direction: column; gap: 16px; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span id="status-dot" class="dot"></span>
      <span id="assistant-title">Nova Assistant</span>
    </div>
    <div class="meta">
      <span class="pill" id="status-pill">Status: idle</span>
      <span class="pill" id="stt-pill">STT: google</span>
      <span class="pill" id="tts-pill">TTS: pyttsx3</span>
      <span class="pill" id="llm-pill">LLM: none</span>
    </div>
  </header>

  <main>
    <section class="card">
      <h2>Conversation</h2>
      <div id="chat-log" class="chat-log"></div>
      <form id="cmd-form" class="controls">
        <input id="cmd-input" type="text" placeholder="Type a command, e.g. 'Check the weather in Tokyo'..." autocomplete="off" />
        <button type="submit" class="primary">Send</button>
        <button type="button" id="mic-btn" title="Listen via server microphone">Speak (Mic)</button>
        <button type="button" id="stop-btn" class="danger">Stop Speaking</button>
      </form>
      <div class="quick">
        <button data-cmd="What time is it?">Time</button>
        <button data-cmd="What's the weather?">Weather</button>
        <button data-cmd="Read 3 technology news headlines">Tech News</button>
        <button data-cmd="List my reminders">Reminders</button>
        <button data-cmd="Check system status">System Status</button>
        <button data-cmd="What's on my shopping list?">Shopping List</button>
        <button data-cmd="Help">Help</button>
      </div>
    </section>

    <section class="stack">
      <div class="card">
        <h2>Timers &amp; Reminders</h2>
        <ul id="timers-list" class="items"></ul>
        <ul id="reminders-list" class="items"></ul>
      </div>
      <div class="card">
        <h2>Notes &amp; Lists</h2>
        <ul id="notes-list" class="items"></ul>
        <div id="named-lists"></div>
      </div>
    </section>
  </main>

  <script>
    const chatLog = document.getElementById('chat-log');
    const cmdForm = document.getElementById('cmd-form');
    const cmdInput = document.getElementById('cmd-input');
    const micBtn = document.getElementById('mic-btn');
    const stopBtn = document.getElementById('stop-btn');

    function escapeHtml(str) {
      return str.replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
    }

    function renderState(s) {
      document.getElementById('assistant-title').textContent = s.assistant_name + ' Assistant';
      const dot = document.getElementById('status-dot');
      dot.className = 'dot ' + s.status;
      document.getElementById('status-pill').textContent = 'Status: ' + s.status;
      document.getElementById('stt-pill').textContent = 'STT: ' + s.stt_backend;
      document.getElementById('tts-pill').textContent = 'TTS: ' + (s.tts_enabled ? s.tts_backend : 'off');
      document.getElementById('llm-pill').textContent = 'LLM: ' + s.llm_provider;

      chatLog.innerHTML = s.history.length
        ? s.history.map(m => `<div class="msg ${m.role}">${escapeHtml(m.text)}<small>${escapeHtml(m.time)}</small></div>`).join('')
        : '<div class="empty">Say or type a command to begin.</div>';
      chatLog.scrollTop = chatLog.scrollHeight;

      const timersEl = document.getElementById('timers-list');
      timersEl.innerHTML = s.timers.map(t =>
        `<li><span>⏱ <b>${escapeHtml(t.label)}</b> — ${escapeHtml(t.remaining_text)}</span>` +
        `<button class="danger" onclick="postAction('/api/timers/cancel', {id:'${t.id}'})">Cancel</button></li>`
      ).join('');

      const remEl = document.getElementById('reminders-list');
      remEl.innerHTML = s.reminders.length
        ? s.reminders.map(r =>
            `<li><span>🔔 ${escapeHtml(r.text)} <small style="color:#94a3b8">(${escapeHtml(r.remind_at)})</small></span>` +
            `<button class="danger" onclick="postAction('/api/reminders/delete', {id:'${r.id}'})">Delete</button></li>`
          ).join('')
        : (s.timers.length ? '' : '<li class="empty">No active timers or reminders.</li>');

      const notesEl = document.getElementById('notes-list');
      notesEl.innerHTML = s.notes.length
        ? s.notes.map(n =>
            `<li><span>📝 ${escapeHtml(n.text)}</span>` +
            `<button class="danger" onclick="postAction('/api/notes/delete', {id:'${n.id}'})">Delete</button></li>`
          ).join('')
        : '<li class="empty">No saved notes.</li>';

      const listsEl = document.getElementById('named-lists');
      const entries = Object.entries(s.lists || {});
      listsEl.innerHTML = entries.map(([name, items]) =>
        `<div style="margin-top:8px"><strong style="font-size:0.85rem;color:#94a3b8;text-transform:capitalize">${escapeHtml(name)} list:</strong>` +
        `<div style="font-size:0.9rem;margin-top:4px">${items.map(escapeHtml).join(', ')}</div></div>`
      ).join('');
    }

    async function refreshState() {
      try {
        const res = await fetch('/api/state');
        if (res.ok) renderState(await res.json());
      } catch (_) {}
    }

    async function postAction(url, body) {
      const res = await fetch(url, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body || {})
      });
      if (res.ok) {
        const data = await res.json();
        if (data.state) renderState(data.state);
        else refreshState();
      }
    }

    cmdForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const text = cmdInput.value.trim();
      if (!text) return;
      cmdInput.value = '';
      await postAction('/api/command', {text});
    });

    document.querySelectorAll('.quick button').forEach(btn => {
      btn.addEventListener('click', () => postAction('/api/command', {text: btn.dataset.cmd}));
    });

    micBtn.addEventListener('click', async () => {
      micBtn.disabled = true;
      micBtn.textContent = 'Listening...';
      try { await postAction('/api/listen', {}); }
      finally {
        micBtn.disabled = false;
        micBtn.textContent = 'Speak (Mic)';
      }
    });

    stopBtn.addEventListener('click', () => postAction('/api/interrupt', {}));

    refreshState();
    setInterval(refreshState, 2000);
  </script>
</body>
</html>
"""


class WebDashboardServer:
    """Threaded HTTP server exposing the companion dashboard and assistant REST API."""

    def __init__(
        self,
        assistant: PersonalAssistant,
        host: str = "127.0.0.1",
        port: int = 8765,
    ) -> None:
        self.assistant = assistant
        self.host = host
        self.port = port
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        actual_port = self._server.server_address[1] if self._server else self.port
        return f"http://{self.host}:{actual_port}"

    def start(self, background: bool = True) -> str:
        assistant = self.assistant

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                logger.debug("WebDashboard: " + fmt, *args)

            def _send_json(self, payload: dict, status: int = 200) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                try:
                    return json.loads(raw.decode("utf-8"))
                except Exception:
                    return {}

            def do_GET(self) -> None:
                if self.path == "/" or self.path.startswith("/index.html"):
                    html_bytes = _DASHBOARD_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
                    return

                if self.path == "/api/state":
                    self._send_json(assistant.get_snapshot())
                    return

                self._send_json({"error": "Not found"}, status=404)

            def do_POST(self) -> None:
                body = self._read_json()

                if self.path == "/api/command":
                    text = str(body.get("text", "")).strip()
                    if not text:
                        self._send_json({"error": "Missing command text"}, status=400)
                        return
                    speak = bool(body.get("speak", True))
                    result = assistant.handle_command(text, speak=speak)
                    self._send_json(
                        {
                            "intent": result.intent.value,
                            "response": result.response,
                            "should_exit": result.should_exit,
                            "state": assistant.get_snapshot(),
                        }
                    )
                    return

                if self.path == "/api/listen":
                    try:
                        heard = assistant.listener.listen_once()
                    except Exception as exc:
                        self._send_json({"error": str(exc)}, status=500)
                        return
                    if not heard:
                        self._send_json(
                            {"heard": "", "response": "", "state": assistant.get_snapshot()}
                        )
                        return
                    result = assistant.handle_command(heard, speak=True)
                    self._send_json(
                        {
                            "heard": heard,
                            "intent": result.intent.value,
                            "response": result.response,
                            "state": assistant.get_snapshot(),
                        }
                    )
                    return

                if self.path == "/api/interrupt":
                    assistant.speaker.interrupt()
                    self._send_json({"ok": True, "state": assistant.get_snapshot()})
                    return

                if self.path == "/api/reminders/delete":
                    rem_id = str(body.get("id", "")).strip()
                    removed = assistant.reminders.delete_reminder(rem_id)
                    self._send_json({"removed": removed is not None, "state": assistant.get_snapshot()})
                    return

                if self.path == "/api/timers/cancel":
                    timer_id = str(body.get("id", "")).strip()
                    removed = assistant.timers.cancel_timer(timer_id)
                    self._send_json({"removed": removed is not None, "state": assistant.get_snapshot()})
                    return

                if self.path == "/api/notes/delete":
                    note_id = str(body.get("id", "")).strip()
                    removed = assistant.notes.delete_note(note_id)
                    self._send_json({"removed": removed is not None, "state": assistant.get_snapshot()})
                    return

                self._send_json({"error": "Not found"}, status=404)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        if background:
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                name="assistant-web-dashboard",
                daemon=True,
            )
            self._thread.start()
            return self.url

        self._server.serve_forever()
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
