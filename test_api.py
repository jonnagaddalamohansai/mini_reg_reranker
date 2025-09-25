import requests

url = "http://127.0.0.1:8000/ask"
payload = {
    "q": "What is AI?",
    "k": 2,
    "mode": "reranker"
}

res = requests.post(url, json=payload)
print(res.json())
