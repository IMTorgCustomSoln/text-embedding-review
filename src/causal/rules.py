import os
import xml.etree.ElementTree as ET
from rdflib import Graph, URIRef, Literal, Namespace, RDF, RDFS, OWL
from owlready2 import get_ontology, types, sync_reasoner_hermit, Thing, ObjectProperty
from clingo.control import Control

# Define a shared base URI for our economic namespace
BASE_URI = "http://example.org"
ECON = Namespace(BASE_URI)

# =====================================================================
# 1. RDFLIB: DATA INGESTION & FORMATTING
# =====================================================================
# Simulating our ingested academic causal graph data from XML
xml_data = """
<CausalKnowledgeGraph>
  <Entities>
    <Entity id="OPEC_Shock" label="OPEC Oil Price Hike" type="SupplyShock"/>
    <Entity id="Stagflation" label="1970s Stagflation" type="EconomicCrisis"/>
    <Entity id="Stagflation" label="1970s Stagflation" type="EconomicBoom"/> <!-- Contradiction! -->
    <Entity id="US_Recession" label="Severe US Recession" type="EconomicCrisis"/>
  </Entities>
  <CausalChains>
    <Chain>
      <Cause>OPEC_Shock</Cause>
      <Mechanism>triggered</Mechanism>
      <Effect>Stagflation</Effect>
    </Chain>
    <Chain>
      <Cause>Stagflation</Cause>
      <Mechanism>ledTo</Mechanism>
      <Effect>US_Recession</Effect>
    </Chain>
  </CausalChains>
</CausalKnowledgeGraph>
"""

def parse_xml_to_rdf(xml_str):
    g = Graph()
    g.bind("econ", ECON)
    root = ET.fromstring(xml_str)
    
    # Parse Entities and Types
    for ent in root.findall(".//Entity"):
        ent_uri = URIRef(BASE_URI + ent.get("id"))
        type_uri = URIRef(BASE_URI + ent.get("type"))
        g.add((ent_uri, RDF.type, type_uri))
        g.add((ent_uri, RDFS.label, Literal(ent.get("label"))))
        
    # Parse Causal Edges
    for chain in root.findall(".//Chain"):
        cause = URIRef(BASE_URI + chain.find("Cause").text)
        mech = URIRef(BASE_URI + chain.find("Mechanism").text)
        effect = URIRef(BASE_URI + chain.find("Effect").text)
        g.add((cause, mech, effect))
        
    return g

rdf_graph = parse_xml_to_rdf(xml_data)


# =====================================================================
# 2. OWLREADY2: TAXONOMIC & PROPERTY DOMAIN/RANGE REASONING
# =====================================================================
def run_owlready_reasoner():
    print("\n--- Running Owlready2 (RDFS/OWL Structural Taxonomy) ---")
    onto = get_ontology(BASE_URI)
    
    with onto:
        # Define taxonomic schema / hierarchies
        class EconomicEvent(Thing): pass
        class MacroeconomicTrend(EconomicEvent): pass
        class EconomicCrisis(MacroeconomicTrend): pass
        class EconomicBoom(MacroeconomicTrend): pass
        class SupplyShock(EconomicEvent): pass
        
        # Define properties and their boundaries (Domain & Range)
        class triggered(ObjectProperty):
            domain = [SupplyShock]
            range  = [MacroeconomicTrend]

    # Dynamically inject the raw data parsed by rdflib into our ontology
    for s, p, o in rdf_graph:
        s_name, p_name = str(s).split("#")[-1], str(p).split("#")[-1]
        if p == RDF.type:
            o_name = str(o).split("#")[-1]
            if o_name in onto.classes():
                onto[o_name](s_name)
        elif p != RDFS.label:
            o_name = str(o).split("#")[-1]
            if s_name in onto.entities and o_name in onto.entities:
                getattr(onto[s_name], p_name).append(onto[o_name])

    # Run the HermiT semantic reasoner
    sync_reasoner_hermit()
    
    # Check for implicit inheritance: Did EconomicCrisis objects inherit MacroeconomicTrend traits?
    print(f"Is EconomicCrisis a subclass of MacroeconomicTrend?: {EconomicCrisis in MacroeconomicTrend.subclasses()}")
    print(f"Stagflation dynamic classes after reasoning: {onto['Stagflation'].is_a}")


# =====================================================================
# 3. CLINGO: RELATIONAL PROPERTIES & CONTRADICTION DETECTION
# =====================================================================
def run_clingo_rules():
    print("\n--- Running Clingo (Relational Logic & Contradiction Checking) ---")
    
    # 1. Define symbolic logic rules
    asp_program = """
    % --- Relational Logic (Transitive Causality) ---
    % If a property triggers or leads to something, it is a causal connection
    causal_edge(X, Y) :- edge(X, triggered, Y).
    causal_edge(X, Y) :- edge(X, ledto, Y).
    
    % Causal chain propagation via transitivity
    causal_chain(X, Y) :- causal_edge(X, Y).
    causal_chain(X, Z) :- causal_chain(X, Y), causal_chain(Y, Z), X != Z.

    % --- Integrity Constraints & Contradiction Detection ---
    % Error Type A: Disjoint Class Violation
    contradiction(X, disjoint_class_error) :- is_a(X, economiccrisis), is_a(X, economicboom).
    
    % Error Type B: Causal Cycle / Asymmetric Violation (An event cannot cause itself)
    contradiction(X, causal_cycle_error) :- causal_chain(X, X).

    #show causal_chain/2.
    #show contradiction/2.
    """
    
    # 2. Convert RDF triple statements into Clingo Ground Facts
    facts = []
    for s, p, o in rdf_graph:
        s_lbl = str(s).split("#")[-1].lower()
        p_lbl = str(p).split("#")[-1].lower()
        o_lbl = str(o).split("#")[-1].lower()
        
        if p == RDF.type:
            facts.append(f"is_a({s_lbl}, {o_lbl}).")
        elif p != RDFS.label:
            facts.append(f"edge({s_lbl}, {p_lbl}, {o_lbl}).")
            
    full_asp = "\n".join(facts) + "\n" + asp_program
    
    # 3. Solve the Answer Set
    ctl = Control()
    ctl.add("base", [], full_asp)
    ctl.ground([("base", [])])
    
    def on_model(model):
        for atom in model.symbols(shown=True):
            name = atom.name
            args = atom.arguments
            if name == "causal_chain":
                print(f"Deduced Chain: {args[0]} directly or indirectly drove -> {args[1]}")
            elif name == "contradiction":
                print(f"⚠️ CONTRADICTION DETECTED: Node '{args[0]}' triggered a [{args[1]}]")

    ctl.solve(on_model=on_model)

# =====================================================================
# MAIN RUNNER
# =====================================================================
if __name__ == "__main__":
    run_owlready_reasoner()
    run_clingo_rules()

