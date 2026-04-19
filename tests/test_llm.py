import base64
import json
import requests

LLM_URL = "http://192.168.1.11:1234/v1/chat/completions"
LLM_MODEL = "qwen2.5-vl-7b-instruct"  # replace with your exact model id

# Use the test.jpg captured earlier
with open("test.jpg", "rb") as f:
    b64 = base64.b64encode(f.read()).decode("utf-8")

payload = {
    "model": LLM_MODEL,
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image in one short sentence."},
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        ]
    }],
    "temperature": 0.2,
    "max_tokens": 150
}

print("Sending request...")
r = requests.post(LLM_URL, json=payload, timeout=60)
r.raise_for_status()
data = r.json()
print("\nResponse:")
print(data["choices"][0]["message"]["content"])
print("\nTokens used:", data.get("usage"))