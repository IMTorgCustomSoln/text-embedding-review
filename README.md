
# World View

Tools to extract, analyze, and compare implicit mental models from text.


## Usage

```bash
uv sync
uv run pytest --collect-only
uv run pytest tests/test_causal.py
```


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