import time
from pathlib import Path

from openai import APIConnectionError, APITimeoutError, OpenAI

# 1. Settings: which model, where it runs (Ollama on this PC), which prompt file
MODEL = "llama3.2:3b"
PROMPT_VERSION = "v1"
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=60)

# 2. The chat list. It starts with only the system message.
system_prompt = Path(f"prompts/system_{PROMPT_VERSION}.txt").read_text().strip()
messages = [{"role": "system", "content": system_prompt}]

# 3. Repeat for every message you type
while True:
    user_text = input("You: ")

    # /exit stops the program
    if user_text == "/exit":
        break

    # /reset clears the memory and keeps only the system message
    if user_text == "/reset":
        messages = messages[:1]
        print("Memory cleared.")
        continue

    # Add your message to the list
    messages.append({"role": "user", "content": user_text})

    answer = ""
    usage = None
    first_text_time = None
    start = time.perf_counter()  # start the stopwatch

    try:
        # Send the whole list to the model. stream=True means "send the answer in pieces"
        stream = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},  # also send the token counts
        )

        # Print each piece when it arrives, and join the pieces into one full answer
        print("Bot: ", end="")
        for chunk in stream:
            if chunk.usage:
                usage = chunk.usage
            if not chunk.choices:  # the last chunk has token counts but no text
                continue
            text = chunk.choices[0].delta.content or ""
            if text and first_text_time is None:
                first_text_time = time.perf_counter()  # first piece arrived
            print(text, end="", flush=True)
            answer = answer + text
        print()

    # If something goes wrong, show a clear message and remove the unanswered question
    except APITimeoutError:
        print("The model took too long to answer. Try again.")
        messages.pop()
        continue
    except APIConnectionError:
        print("Ollama is not running. Start it and try again.")
        messages.pop()
        continue

    total = time.perf_counter() - start

    # Save the bot's answer, so it remembers what it said
    messages.append({"role": "assistant", "content": answer})

    # Show the numbers for this answer
    if usage and first_text_time:
        ttft = first_text_time - start
        print(
            f"[{MODEL} | prompt={PROMPT_VERSION} | in={usage.prompt_tokens} "
            f"out={usage.completion_tokens} | TTFT={ttft:.2f}s | total={total:.2f}s]"
        )
