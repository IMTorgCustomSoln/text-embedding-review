from src import config_env

import requests
import ollama


config = config_env.get_environment()

def test_ollama_embeddings():
    # Correct URL to use inside your Dev Container application
    OLLAMA_INTERNAL_URL = f"{config['endpoints']['ollama']}/api/embeddings"
    payload = {
        "model": config['model_ids']['embeddings'][0],
        "prompt": "The sky is blue because of Rayleigh scattering."
    }
    response = requests.post(OLLAMA_INTERNAL_URL, json=payload)
    assert len(response.json()['embedding']) == 768

def test_ollama_generate():
    # Correct URL to use inside your Dev Container application
    OLLAMA_INTERNAL_URL = f"{config['endpoints']['ollama']}/api/generate"
    payload = {
        "model": config['model_ids']['tiny'][1],
        "prompt": "The sky is blue because of Rayleigh scattering.",
        "stream": False
    }
    response = requests.post(OLLAMA_INTERNAL_URL, json=payload, timeout=60)
    assert type(response.json()['response']) == str

def test_ollama_client():
    response = ollama.chat(
        model=config['model_ids']['tiny'][1],
        messages=[
            {
                'role': 'user',
                'content': "The sky is blue because of Rayleigh scattering.",
            },
        ],
    )
    print(response['message']['content'])
    assert type(response['message']['content']) == str