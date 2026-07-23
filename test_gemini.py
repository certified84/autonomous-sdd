import os
import time
from dotenv import load_dotenv
from litellm import completion

load_dotenv()

model = os.getenv("GEMINI_MODEL", "gemini/gemini-2.5-flash")
key = os.getenv("GEMINI_API_KEY")

print(f"Model: {model}")
print(f"Key present: {bool(key)} (len={len(key) if key else 0})")
print("Sending test request...")

t0 = time.time()
resp = completion(
    model=model,
    messages=[
        {"role": "system", "content": "You reply in one short sentence."},
        {"role": "user", "content": "Say 'gemini works' and nothing else."},
    ],
    temperature=0,
    api_key=key,
)
dt = time.time() - t0

print(f"\nLatency: {dt:.2f}s")
print(f"Response: {resp['choices'][0]['message']['content']}")
usage = resp.get("usage", {})
print(f"Tokens: in={usage.get('prompt_tokens')} out={usage.get('completion_tokens')}")
