from src.doc import Doc
from src.kg import KgFactory, KnowledgeGraph

import kglab


kg_factory = KgFactory()


def test_causal():
    text_filepath = './data/econ/simple.txt'
    doc = Doc(filepath=text_filepath)
    doc.load()
    text = doc.get_text()  #TODO:modify to enable abstracts
    kg = kg_factory.build(text=text)
    assert type(kg) == KnowledgeGraph
    assert len( kg.get_triples() ) == 2
    is_consistent = kg.check_consistency()  #TODO:add rules
    assert type(kg.kg_consistent) == kglab.KnowledgeGraph
    kg.apply_reasoner_rules()
    assert type(kg.kg_enriched) == kglab.KnowledgeGraph
    assert True == True