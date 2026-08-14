"""
Docstring

"""

import kglab
import owlready2
import rdflib

from rdflib import URIRef, Literal
from rdflib.namespace import FOAF, RDF


from pathlib import Path




class KgFactory:

    def __init__(self):
        pass

    def build(self, xml_or_triplet_lst):
        kg = KnowledgeGraph(xml_or_triplet_lst)
        return kg


class KnowledgeGraph:

    def __init__(self, xml_or_triplet_lst):
        self.base_uri = "http://example.org{}"
        self.kg_kglab = kglab.KnowledgeGraph()
        if type(xml_or_triplet_lst) == list:
            triplets = xml_or_triplet_lst
            self._add_triplets(triplets)
        elif Path(xml_or_triplet_lst).is_file:
            xml = xml_or_triplet_lst
            self.kg_kglab.load_rdf(xml, format='xml')
        self.kg_consistent = None
        self.kg_enriched = None

    def _add_triplets(self, triplets):
        # Convert strings to URIRefs and add to the graph
        # (A namespace like 'http://example.org' creates valid URIs from your strings)
        for triplet in triplets:
            subj = triplet.subject
            relation = triplet.relation
            obj = triplet.object
            triplet = [URIRef(self.base_uri.format(item)) for item in [subj, relation, obj]]
            self.kg_kglab.add(*triplet)

    def get_triples(self):
        for s, p, o in self.kg_kglab._g:
            print(f"Subject: {s} | Predicate: {p} | Object: {o}")

    def check_consistency(self, rules):
        pass

    def apply_reasoner_rules(self, rules):
        pass
