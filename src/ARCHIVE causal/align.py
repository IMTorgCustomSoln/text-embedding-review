"""
# Ontology Alignment and Instance Matching

To align, compare, and merge the resulting Knowledge Graphs (KGs) extracted from multiple texts, you need a process called Ontology Alignment and Instance Matching (Entity Resolution).

The industry-standard approach uses a Two-Pass Hybrid Pipeline:

* Lexical & Vector Similarity (Pass 1): Find high-probability matches using lexical distances and embedding text vectors.
* Structural & Topological Matching (Pass 2): Validate matches by looking at their graph context (e.g., if two entities both cause the exact same effect, they are likely identical).

"""

import xml.etree.ElementTree as ET
import kglab
import pandas as pd
import numpy as np
from rdflib import URIRef, RDF, Namespace
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory
from scipy.spatial.distance import cdist

# Shared pipeline namespace configuration
BASE_URI = "http://example.org"
ECON = Namespace(BASE_URI)

# =====================================================================
# SAMPLE DATA: Two disparate papers with matching graph geometry
# =====================================================================
paper_1_xml = """
<CausalKnowledgeGraph doc_id="paper_01">
  <Entities>
    <Entity id="OPEC_Price_Hike" label="OPEC Oil Price Hike"/>
    <Entity id="Inflation_1970s" label="1970s Stagflation"/>
  </Entities>
  <CausalChains>
    <Chain><Cause>OPEC_Price_Hike</Cause><Mechanism>triggered</Mechanism><Effect>Inflation_1970s</Effect></Chain>
  </CausalChains>
</CausalKnowledgeGraph>
"""

paper_2_xml = """
<CausalKnowledgeGraph doc_id="paper_02">
  <Entities>
    <Entity id="Oil_Shock_73" label="1973 Oil Supply Shock"/>
    <Entity id="Economic_Recession" label="Severe US Recession"/>
  </Entities>
  <CausalChains>
    <Chain><Cause>Oil_Shock_73</Cause><Mechanism>ledTo</Mechanism><Effect>Economic_Recession</Effect></Chain>
  </CausalChains>
</CausalKnowledgeGraph>
"""

# =====================================================================
# PHASE 1: KGLAB DATA INGESTION & CO-ORDINATION
# =====================================================================
print("--- Phase 1: Ingesting Data via kglab ---")

# Initialize kglab KnowledgeGraph Core
kg = kglab.KnowledgeGraph()
kg.rdf_graph().bind("master", ECON)


def ingest_xml_to_kglab(kg_instance, xml_str):
    """Parses local document XML straight into the central kglab graph engine."""
    root = ET.fromstring(xml_str)
    doc_id = root.get("doc_id")

    for chain in root.findall(".//Chain"):
        # Localize URIs by prefixing document ID to maintain absolute origin safety
        cause_uri = URIRef(f"{BASE_URI}{doc_id}_{chain.find('Cause').text}")
        effect_uri = URIRef(f"{BASE_URI}{doc_id}_{chain.find('Effect').text}")
        mechanism_uri = URIRef(f"{BASE_URI}{chain.find('Mechanism').text}")

        # Add assertions directly to the backend rdflib graph managed by kglab
        kg_instance.rdf_graph().add((cause_uri, mechanism_uri, effect_uri))


# Load both academic files into kglab
ingest_xml_to_kglab(kg, paper_1_xml)
ingest_xml_to_kglab(kg, paper_2_xml)

# Use kglab's native pandas generator to extract a clean array matrix
# This strips away RDF wrapper layers into a raw text representation
df_triples = kg.to_pandas()

# Rename columns to match PyKEEN expected syntax exactly
df_triples = df_triples.rename(
    columns={"subject": "head", "predicate": "relation", "object": "tail"}
)
print(
    f"kglab clean matrix representation (Total Triples: {len(df_triples)}):\n",
    df_triples,
)


# =====================================================================
# PHASE 2: PYKEEN TRANSLATIONAL GEOMETRY EMBEDDING
# =====================================================================
print("\n--- Phase 2: Processing Matrix via PyKEEN ---")

# Convert the kglab clean pandas dataframe into PyKEEN Triples
triples_factory = TriplesFactory.from_labeled_triples(
    triples=df_triples[["head", "relation", "tail"]].to_numpy(),
)

# Train a translational graph embedding model (TransE)
# This mathematical model maps: Vector(Head) + Vector(Relation) ≈ Vector(Tail)
result = pipeline(
    training=triples_factory,
    testing=triples_factory,
    model="TransE",
    epochs=25,
    training_loop="slcwa",  # Stochastic Local Closed World Assumption
    random_seed=42,
    device="cpu",  # Change to 'cuda' if running on a GPU
)

# Extract learned high-dimensional structural arrays
entity_embeddings = result.model.entity_representations[0]().detach().numpy()
entity_to_id = triples_factory.entity_to_id


# =====================================================================
# PHASE 3: CROSS-DOCUMENT NODE COMPARISON & ALIGNMENT
# =====================================================================
print("\n--- Phase 3: Structural Vector Alignment Metrics ---")

# Pull out specific candidate entities to test our cross-document mappings
entities_to_compare = [
    f"{BASE_URI}paper_01_OPEC_Price_Hike",
    f"{BASE_URI}paper_02_Oil_Shock_73",
    f"{BASE_URI}paper_01_Inflation_1970s",
    f"{BASE_URI}paper_02_Economic_Recession",
]

# Fetch vectors out of our matrix using PyKEEN mappings
vector_matrix = []
for ent in entities_to_compare:
    ent_id = entity_to_id[ent]
    vector_matrix.append(entity_embeddings[ent_id])

vector_matrix = np.array(vector_matrix)

# Run Cosine Metric Distance over the structural array
similarity_matrix = 1 - cdist(vector_matrix, vector_matrix, "cosine")

# Evaluate alignments between paper 1 nodes and paper 2 nodes
for i in range(len(entities_to_compare)):
    for j in range(i + 1, len(entities_to_compare)):
        ent1_short = entities_to_compare[i].split("#")[-1]
        ent2_short = entities_to_compare[j].split("#")[-1]

        # Isolate cross-document comparison vectors
        if ent1_short.split("_")[0] != ent2_short.split("_")[0]:
            score = similarity_matrix[i][j]
            print(
                f"Vector Space Match: [{ent1_short}] <===> [{ent2_short}] Matrix Score: {score:.4f}"
            )
