"""
Terminal chat with ARAM-Distilled. Streams tokens directly to terminal.
Usage: $env:PYTHONUTF8="1"; python chat.py
"""
import os, sys, threading
os.environ["PYTHONUTF8"] = "1"
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
load_dotenv()

SYSTEM_PROMPT = """You are an expert forensic financial auditor. You can answer any financial question, audit scenario, or forensic accounting topic.

When given a financial disclosure to audit, use this format:
**Risk Rating: [CRITICAL / HIGH / MEDIUM / LOW]**

**Key Findings:**
1. **[Pattern]:** Explanation with numbers and standards (cite ASC/SOX/ISA).
2. **[Pattern]:** Explanation.
3. **[Pattern]:** Explanation.

**Verdict:** One sentence.

For general questions, answer directly. No disclaimers. Be adversarial."""

model = None
tokenizer = None

def load():
    global model, tokenizer
    from huggingface_hub import login
    from unsloth import FastLanguageModel
    hf_token = os.getenv("HUGGING_FACE_API_KEY", "").strip()
    login(token=hf_token, add_to_git_credential=False)
    print("Loading model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="model_output/final_adapter",
        max_seq_length=2048, dtype=None, load_in_4bit=True, token=hf_token,
    )
    FastLanguageModel.for_inference(model)
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    print("Ready.\n")

def ask(history):
    from transformers import TextIteratorStreamer
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=180)
    threading.Thread(target=lambda: model.generate(
        input_ids=inputs, max_new_tokens=700, temperature=0.3,
        do_sample=True, pad_token_id=tokenizer.eos_token_id, streamer=streamer,
    ), daemon=True).start()

    print("\n[ARAM]", end=" ", flush=True)
    full = ""
    in_thought = False
    for token in streamer:
        full += token
        if "<|thought|>" in full: in_thought = True
        if "<|/thought|>" in full: in_thought = False
        if not in_thought and "<|/thought|>" not in token:
            print(token, end="", flush=True)
    print("\n")
    return full

def main():
    load()
    print("=" * 60)
    print("ARAM Audit Agent  |  'quit' to exit  |  'clear' to reset")
    print("=" * 60 + "\n")
    history = []
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye."); break
        if not user: continue
        if user.lower() == "quit": break
        if user.lower() == "clear":
            history = []
            print("Cleared.\n")
            continue
        history.append({"role": "user", "content": user})
        resp = ask(history)
        history.append({"role": "assistant", "content": resp})

if __name__ == "__main__":
    main()
