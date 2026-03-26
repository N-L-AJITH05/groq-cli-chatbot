from dotenv import load_dotenv
load_dotenv()

from groq import Groq
import json
import datetime

# ── setup ────────────────────────────────────────────
client = Groq()
MODEL    = "llama-3.1-8b-instant"
TEMP     = 0.7
MAX_TOK  = 500

SYSTEM_PROMPT = """You are Buddy, a smart and friendly assistant.
- Be concise — keep replies under 4 sentences unless asked for more
- If you don't know something, say so honestly
- Remember everything the user tells you in this conversation"""

# ── conversation history ─────────────────────────────
history = [
    {"role": "system", "content": SYSTEM_PROMPT}
]
total_tokens_used = 0


# ── chat function ────────────────────────────────────
def chat(user_msg):
    global total_tokens_used

    # step 1 — add user message to history
    history.append({"role": "user", "content": user_msg})

    # step 2 — call API with streaming
    response = client.chat.completions.create(
        model=MODEL,
        messages=history,
        temperature=TEMP,
        max_tokens=MAX_TOK,
        stream=True
    )

    # step 3 — stream tokens to terminal
    print("\nBuddy: ", end="", flush=True)
    full_reply = ""
    for chunk in response:
        token = chunk.choices[0].delta.content or ""
        print(token, end="", flush=True)
        full_reply += token
    print()  # newline after reply

    # step 4 — save reply to history
    history.append({"role": "assistant", "content": full_reply})

    return full_reply


# ── summary function ─────────────────────────────────
def save_summary():
    print("\nBuddy: Generating summary...", flush=True)

    # ask the model to summarise the conversation as JSON
    summary_response = client.chat.completions.create(
        model=MODEL,
        messages=history + [{
            "role": "user",
            "content": "Summarise our entire conversation in JSON like: {\"topics\": [\"string\"], \"key_facts_learned\": [\"string\"], \"total_messages\": number}"
        }],
        response_format={"type": "json_object"},
        temperature=0
    )

    summary = json.loads(summary_response.choices[0].message.content)
    summary["date"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    summary["total_turns"] = len([m for m in history if m["role"] == "user"])

    # save to file
    filename = f"chat_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(filename, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to {filename}")
    print(json.dumps(summary, indent=2))


# ── special commands ─────────────────────────────────
def handle_command(user_input):
    if user_input == "/history":
        print(f"\n--- {len(history)-1} messages in history ---")
        for msg in history[1:]:   # skip system prompt
            role = "You" if msg["role"] == "user" else "Buddy"
            preview = msg["content"][:60] + "..." if len(msg["content"]) > 60 else msg["content"]
            print(f"  {role}: {preview}")
        return True

    if user_input == "/clear":
        history.clear()
        history.append({"role": "system", "content": SYSTEM_PROMPT})
        print("  History cleared.")
        return True

    if user_input == "/help":
        print("\n  Commands:")
        print("  /history — show conversation history")
        print("  /clear   — clear conversation history")
        print("  /help    — show this menu")
        print("  quit     — save summary and exit")
        return True

    return False  # not a command


# ── main loop ────────────────────────────────────────
def main():
    print("=" * 50)
    print("  Buddy — your CLI chatbot")
    print("  Type /help for commands, 'quit' to exit")
    print("=" * 50 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except KeyboardInterrupt:
            # handles Ctrl+C gracefully
            print("\n\nBuddy: Caught Ctrl+C — goodbye!")
            save_summary()
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            save_summary()
            break

        # handle special commands
        if user_input.startswith("/"):
            handle_command(user_input)
            continue

        # normal chat
        chat(user_input)
        print()


if __name__ == "__main__":
    main()