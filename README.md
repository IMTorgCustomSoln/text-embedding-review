
# World View

Tools to extract, analyze, and compare implicit mental models from text.


## Usage

This project requires Ollama and some models.  With a MacBook Air M3 with 24GB of Unified Memory, plan for the following:

* Run 8B to 14B parameter models quantized to 4-bit or 5-bit
* Limit context length to 4,096 or 8,192 tokens
* Avoid background Swap by closing memory-heavy apps like Google Chrome to prevent Mac from swapping memory to the slower SSD.


### Host Setup

You may use several Ollama models for testing.  It is best to maintain models on your host machine so they can be shared with other projects that use Ollama, also.

```docker-compose.yml
    volumes:
      - ~/.ollama_docker_share:/root/.ollama
```

This maps Ollama's model storage to a central, hidden directory in your home folder (`~/.ollama_docker_share`).

When you build your next project repository, paste the exact same ollama block and volumes definition at the bottom of its docker-compose.yml. Both containers will seamlessly share the exact same underlying model cache directory.

When the docker containers are running, you can reach Ollama from the host with:

```bash
% curl http://127.0.0
```

However, issues frequently arise using this endpoint.


### Container Usage

Upon starting the 'Dev Container Configuration' Process, VSCode can take several minutes to download artifacts and build.

Check that Ollama is available from the host.  Also, Java should be available for other dependencies.

```bash
% curl http://ollama:11434/
% java --version
```

You are are ready to engage python.

```bash
uv sync
uv run pytest --collect-only
uv run pytest tests/test_causal.py
```

Create a `.env` file with the following and any secrets needed:

```.env
OLLAMA_HOST="http://ollama:11434"
```

You can directly pull models with: `curl http://ollama:11434/api/pull -d '{"model": "llama3.2:latest"}'`.

Review `tests/test_ollama.py` for a basic understanding of the endpoint, model configuration.


## TODO

* model basic econ ontology
  - design rules (ie transitivity) with semantic reasoning (not clingo)
* build nlp extraction pipeline that maps to ontology
  - validate with entity-linker tool
  - add triples to kg
* apply reasoning engine rules
  - probably enrichment only
* apply alignment with multiple kg
  - 2 steps
...
* re-model ontology for causal components