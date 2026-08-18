import requests

# Correct URL to use inside your Dev Container application
OLLAMA_INTERNAL_URL = "http://ollama:11434/api/generate"

payload = {
    "model": "nomic-embed-text",
    "prompt": "The sky is blue because of Rayleigh scattering."
}

response = requests.post(OLLAMA_INTERNAL_URL, json=payload)
print(response.json())
