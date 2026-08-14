"""
Docstring

"""

from src.spacy_pipeline import (
    PipelineContext,
    DocumentChunkerComponent,
    CoreferenceResolverComponent,
    EntityExtractorComponent,
    CausalRelationExtractorComponent,
    ModalityFilterComponent
)

import kglab
import owlready2
import rdflib

from rdflib import URIRef, Literal
from rdflib.namespace import FOAF, RDF

import triplet_extract
import spacy


from pathlib import Path


nlp = spacy.load("en_core_web_sm")




class KgFactory:

    def __init__(self):
        pass

    def build(self, xml_filepath=None, text=None):
        kg = None
        if not (xml_filepath or text):
            kg = KnowledgeGraph()
        elif text:
            kg = KnowledgeGraph(text=text)
        elif xml_filepath:
            kg = KnowledgeGraph(xml_filepath=xml_filepath)
        return kg


class KnowledgeGraph:

    def __init__(self, xml_filepath=None, text=None):
        self.base_uri = "http://example.org{}"
        self.kg_raw = kglab.KnowledgeGraph()
        if not (xml_filepath or text):
            pass
        elif type(text) == str:
                self.set_triples(text)
        elif Path(xml_filepath).is_file:
            self.kg_raw.load_rdf(xml_filepath, format='xml')
            #TODO: set_triples()
        self.kg_consistent = None
        self.kg_enriched = None

    def set_triples(self, text, type='model'):
        # Convert strings to URIRefs and add to the graph
        # (A namespace like 'http://example.org' creates valid URIs from your strings)
        if type == 'model':
            triples = self._get_triples_using_model(text)
        elif type == 'pipeline':
            triples = self._get_triples_using_pipeline(text)
        else:
            raise TypeError("method `set_triples() requires arguments")
        for triple in triples:
            subj = triple.subject
            relation = triple.relation
            obj = triple.object
            triple = [URIRef(self.base_uri.format(item)) for item in [subj, relation, obj]]
            self.kg_raw.add(*triple)

    def get_triples(self, display=False):
        result = []
        for s, p, o in self.kg_raw._g:
            if display:
                print(f"Subject: {s} | Predicate: {p} | Object: {o}")
            result.append( {'s': s, 'p': p, 'o': o} )
        return result

    def _get_triples_using_model(self, text):
        """Get subject-verb-object triples."""
        triples = triplet_extract.extract(text)
        return triples

    def _get_triples_using_pipeline(self, text):
        context = PipelineContext(text)
        pipeline = [
            DocumentChunkerComponent(),
            CoreferenceResolverComponent(),
            EntityExtractorComponent(),
            CausalRelationExtractorComponent(),
            ModalityFilterComponent()
        ]
        for component in pipeline:
            context = component.process(context)
        return context





    def check_consistency(self, rules):
        pass

    def apply_reasoner_rules(self, rules):
        pass
