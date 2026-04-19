"""
ARAM-Distilled chat UI — plain Flask + SSE, no framework nonsense.
Usage: $env:PYTHONUTF8="1"; python chat_ui.py  →  http://localhost:7860
"""
import os, sys, threading, json
os.environ["PYTHONUTF8"] = "1"
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
load_dotenv()

from flask import Flask, request, Response, stream_with_context

app = Flask(__name__)
model = None
tokenizer = None

SYSTEM_PROMPT = """You are an expert forensic financial auditor. You can answer any financial question, audit scenario, or forensic accounting topic.

When given a financial disclosure to audit, use this format:
<|thought|>
CONTROL FAILURE: [what failed]
ACCOUNTING RED FLAG: [specific standard — cite ASC/IFRS/ISA]
FORENSIC LINK: [known fraud pattern]
<|/thought|>

**Risk Rating: [CRITICAL / HIGH / MEDIUM / LOW]**

**Key Findings:**
1. **[Pattern]:** Explanation with numbers and standards.
2. **[Pattern]:** Explanation.
3. **[Pattern]:** Explanation.

**Verdict:** One sentence.

For general questions, answer directly and expertly. No disclaimers. Be adversarial."""


def load_model():
    global model, tokenizer
    from huggingface_hub import login
    from unsloth import FastLanguageModel
    hf_token = os.getenv("HUGGING_FACE_API_KEY", "").strip()
    login(token=hf_token, add_to_git_credential=False)
    print("Loading ARAM-Distilled...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="model_output/final_adapter",
        max_seq_length=2048, dtype=None, load_in_4bit=True, token=hf_token,
    )
    FastLanguageModel.for_inference(model)
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    print("Model ready.")


def generate_stream(messages):
    from transformers import TextIteratorStreamer
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=180
    )
    threading.Thread(target=lambda: model.generate(
        input_ids=inputs, max_new_tokens=700, temperature=0.3,
        do_sample=True, pad_token_id=tokenizer.eos_token_id, streamer=streamer,
    ), daemon=True).start()
    for token in streamer:
        yield token


@app.route("/")
def index():
    return HTML

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    history = data.get("history", [])   # list of {role, content}
    message  = data.get("message", "")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h in history:
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": message})

    def stream():
        yield ": keepalive\n\n"
        for token in generate_stream(messages):
            safe = token.replace("\n", "__NL__")
            yield f"data: {safe}\n\n"
        yield "data: [DONE]\n\n"

    return Response(stream_with_context(stream()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ARAM Audit Agent</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: 'Segoe UI', sans-serif; background: #0d0d0d; color: #e0e0e0; height: 100vh; display: flex; flex-direction: column; }
header { background: #111827; padding: 14px 24px; border-bottom: 1px solid #1f2937; display: flex; align-items: center; gap: 12px; flex-shrink: 0; }
header h1 { font-size: 17px; font-weight: 700; color: #7eb8f7; }
header span { font-size: 11px; color: #6b7280; background: #1f2937; padding: 3px 8px; border-radius: 4px; }
#chat { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 14px; }
.bubble { max-width: 80%; padding: 12px 16px; border-radius: 12px; font-size: 14px; line-height: 1.75; white-space: pre-wrap; word-break: break-word; }
.user { align-self: flex-end; background: #1e3a5f; border-bottom-right-radius: 4px; }
.assistant { align-self: flex-start; background: #1a1a2e; border: 1px solid #2d2d4e; border-bottom-left-radius: 4px; }
.badge { font-size: 10px; font-weight: 700; background: #1e3a5f; color: #7eb8f7; padding: 2px 6px; border-radius: 3px; margin-right: 6px; }
.thinking { color: #6b7280; font-style: italic; }
b, strong { color: #93c5fd; }
.CRITICAL { color: #f87171; font-weight: 700; }
.HIGH     { color: #fb923c; font-weight: 700; }
.MEDIUM   { color: #fbbf24; font-weight: 700; }
.LOW      { color: #4ade80; font-weight: 700; }
#input-area { padding: 14px 20px; background: #111827; border-top: 1px solid #1f2937; display: flex; gap: 10px; flex-shrink: 0; }
#input { flex: 1; background: #1f2937; border: 1px solid #374151; border-radius: 8px; padding: 10px 14px; color: #e0e0e0; font-size: 14px; resize: none; height: 72px; font-family: inherit; }
#input:focus { outline: none; border-color: #7eb8f7; }
#send { background: #1e3a5f; color: #7eb8f7; border: 1px solid #7eb8f7; border-radius: 8px; padding: 0 22px; font-size: 14px; font-weight: 600; cursor: pointer; white-space: nowrap; }
#send:hover { background: #2a4a7f; }
#send:disabled { opacity: 0.4; cursor: not-allowed; }
#clear { background: transparent; color: #6b7280; border: 1px solid #374151; border-radius: 8px; padding: 0 14px; font-size: 13px; cursor: pointer; }
#clear:hover { border-color: #6b7280; color: #9ca3af; }
</style>
</head>
<body>
<header>
  <h1>ARAM-Distilled Audit Agent</h1>
  <span>Gemma 3 4B &bull; QLoRA &bull; 70% Benchmark</span>
</header>
<div id="chat">
  <div class="bubble assistant"><span class="badge">ARAM</span>Ready. Paste a financial disclosure, describe a scenario, or ask any forensic accounting question.</div>
</div>
<div id="input-area">
  <textarea id="input" placeholder="Type anything — paste a 10-K excerpt, describe a company, or ask 'what is channel stuffing?'&#10;&#10;Enter to send  |  Shift+Enter for new line"></textarea>
  <button id="send" onclick="sendMsg()">Audit</button>
  <button id="clear" onclick="clearChat()">Clear</button>
</div>

<script>
const chat = document.getElementById('chat');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');
let history = [];

input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMsg(); }
});

function formatText(raw) {
  // Colour risk ratings
  let t = raw.replace(/\*\*Risk Rating:\s*(CRITICAL|HIGH|MEDIUM|LOW)\*\*/g,
    (_, lvl) => `<span class="${lvl}">⬤ Risk Rating: ${lvl}</span>`);
  // Bold
  t = t.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  // Newlines
  t = t.replace(/\n/g, '<br>');
  return t;
}

async function sendMsg() {
  const text = input.value.trim();
  if (!text || sendBtn.disabled) return;
  input.value = '';
  sendBtn.disabled = true;

  // User bubble
  const u = document.createElement('div');
  u.className = 'bubble user';
  u.textContent = text;
  chat.appendChild(u);
  history.push({ role: 'user', content: text });

  // Assistant bubble
  const a = document.createElement('div');
  a.className = 'bubble assistant';
  a.innerHTML = '<span class="badge">ARAM</span><span class="thinking">Analyzing...</span>';
  chat.appendChild(a);
  chat.scrollTop = chat.scrollHeight;

  let raw = '';
  let thoughtDone = false;

  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, history: history.slice(0, -1) })
    });

    const reader = res.body.getReader();
    const dec = new TextDecoder();

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const chunk = dec.decode(value, { stream: true });
      for (const line of chunk.split('\n')) {
        if (!line.startsWith('data: ')) continue;
        const token = line.slice(6);
        if (token === '[DONE]') break;
        raw += token.replace(/__NL__/g, '\n');

        // Strip thought block from display
        let visible = raw;
        if (raw.includes('<|/thought|>')) {
          visible = raw.split('<|/thought|>').pop().replace(/^\n+/, '');
          thoughtDone = true;
        } else if (raw.includes('<|thought|>')) {
          visible = '';
        }

        a.innerHTML = '<span class="badge">ARAM</span>' +
          (visible ? formatText(visible) : '<span class="thinking">Reasoning...</span>');
        chat.scrollTop = chat.scrollHeight;
      }
    }
  } catch(e) {
    raw = 'Error: ' + e.message;
    a.innerHTML = '<span class="badge">ARAM</span>' + raw;
  }

  const finalVisible = raw.includes('<|/thought|>')
    ? raw.split('<|/thought|>').pop().replace(/^\n+/, '')
    : raw;
  a.innerHTML = '<span class="badge">ARAM</span>' + formatText(finalVisible);
  history.push({ role: 'assistant', content: raw });
  sendBtn.disabled = false;
  chat.scrollTop = chat.scrollHeight;
}

function clearChat() {
  history = [];
  chat.innerHTML = '<div class="bubble assistant"><span class="badge">ARAM</span>Cleared. Ready to audit.</div>';
}
</script>
</body>
</html>"""


if __name__ == "__main__":
    load_model()
    from waitress import serve
    print("\n" + "="*50)
    print("ARAM ready → http://localhost:7860")
    print("="*50 + "\n")
    serve(app, host="0.0.0.0", port=7860, threads=4, channel_timeout=600)
