"""
Docstring

"""
import kglab
import owlready2
import rdflib


class kg_factory:

    def __init__(self):
        pass

    def build(self, xml):
        kg = KnowledgeGraph(xml)
        return kg


class KnowledgeGraph:

    def __init__(self, xml):
        self.kg_kglab = kglab.KnowledgeGraph()
        self.kg_kglab.load_rdf(xml, format='xml')
        self.kg_consistent = None
        self.kg_enriched = None

    def check_consistency(self, rules):
        pass

    def apply_reasoner_rules(self, rules):
        pass
