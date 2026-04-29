import requests
import json

# 测试 Ollama API
url = "http://localhost:11434/api/generate"
payload = {
    "model": "qwen3:4b",
    "prompt": "你好",
    "stream": False
}

print(f"Request URL: {url}")
print(f"Request payload: {json.dumps(payload, ensure_ascii=False, indent=2)}")

try:
    response = requests.post(url, json=payload, timeout=30)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.text[:500]}")
    print(f"Response JSON: {json.dumps(response.json(), ensure_ascii=False, indent=2)}")
except Exception as e:
    print(f"Error: {e}")
