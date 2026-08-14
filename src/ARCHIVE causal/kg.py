import xml.etree.ElementTree as ET
import spacy
from typing import List, Dict, Any, Set

# Initialize spaCy
nlp = spacy.load("en_core_web_sm")

class PipelineContext:
    """Carries the state and extracted graph elements through the pipeline."""
    def __init__(self, text: str):
        self.raw_text: str = text
        self.doc: Any = nlp(text)
        self.entities: Set[str] = set()
        self.relations: List[Dict[str, str]] = []


# =====================================================================
# PIPELINE COMPONENTS (Add, remove, or reorder these freely)
# =====================================================================

class DocumentChunkerComponent:
    """Handles hierarchical chunking and paragraph structural context."""
    def process(self, context: PipelineContext) -> PipelineContext:
        # For academic papers, you would split by structural double-newlines
        paragraphs = [p.strip() for p in context.raw_text.split("\n\n") if p.strip()]
        # In a production system, you would iterate over paragraphs here
        return context

class CoreferenceResolverComponent:
    """Resolves pronouns back to their original historical entities."""
    def process(self, context: PipelineContext) -> PipelineContext:
        # Placeholder: In production, integrate 'crosslingual-coreference' or 'fastcoref'
        # e.g., converts "It caused inflation" -> "OPEC oil price increases caused inflation"
        return context

class EntityExtractorComponent:
    """Extracts historical actors, events, and economic concepts."""
    def process(self, context: PipelineContext) -> PipelineContext:
        for chunk in context.doc.noun_chunks:
            # Clean up determiners for standardized entity names
            clean_text = chunk.root.text if chunk.root.dep_ == "pobj" else chunk.text
            context.entities.add(clean_text.strip("Thethe "))
        for ent in context.doc.ents:
            context.entities.add(ent.text)
        return context

class CausalRelationExtractorComponent:
    """Identifies causal verbs and maps the directional source-to-target chain."""
    def process(self, context: PipelineContext) -> PipelineContext:
        causal_lemmas = {"cause", "trigger", "lead", "result", "spark", "drive"}
        
        for token in context.doc:
            if token.lemma_ in causal_lemmas:
                # Extract subject (cause) and object (effect)
                subjects = [w.text for w in token.lefts if w.dep_ in ("nsubj", "nsubjpass")]
                objects = [w.text for w in token.rights if w.dep_ in ("dobj", "pobj")]
                
                # Extract prepositional targets (e.g., "lead to [inflation]")
                if not objects:
                    for child in token.rights:
                        if child.dep_ == "prep":
                            objects = [w.text for w in child.rights if w.dep_ == "pobj"]

                if subjects and objects:
                    context.relations.append({
                        "source": subjects[0],
                        "type": f"causal_{token.lemma_}",
                        "target": objects[0]
                    })
        return context

class ModalityFilterComponent:
    """Filters out uncertain, conditional, or hypothetical causal chains."""
    def process(self, context: PipelineContext) -> PipelineContext:
        # Remove relations if modal verbs like "might", "may", "could" negate the factuality
        # Simple heuristic: look for modal auxiliaries near the relation
        # For this demo, we assume academic consensus and keep verified chains
        return context


# =====================================================================
# XML GENERATOR & PIPELINE RUNNER
# =====================================================================

class KnowledgeGraphXMLGenerator:
    """Compiles the finalized context pipeline data into structured XML."""
    @staticmethod
    def generate(context: PipelineContext) -> ET.Element:
        root = ET.Element("CausalKnowledgeGraph")
        
        # Build Entities Section
        entities_elem = ET.SubElement(root, "Entities")
        for entity in sorted(context.entities):
            ET.SubElement(entities_elem, "Entity", id=entity.replace(" ", "_"), label=entity)
            
        # Build Causal Chains Section
        relations_elem = ET.SubElement(root, "CausalChains")
        for rel in context.relations:
            relation_elem = ET.SubElement(relations_elem, "Chain")
            ET.SubElement(relation_elem, "Cause").text = rel["source"]
            ET.SubElement(relation_elem, "Mechanism").text = rel["type"]
            ET.SubElement(relation_elem, "Effect").text = rel["target"]
            
        return root


# =====================================================================
# EXECUTION
# =====================================================================
if __name__ == "__main__":
    academic_text = "The OPEC oil price increases caused the 1970s inflation. This shock led to a severe recession in the US."
    
    # 1. Initialize Context
    context = PipelineContext(academic_text)
    
    # 2. Define the Pipeline (Easily add, comment out, or rearrange lines here)
    pipeline = [
        DocumentChunkerComponent(),
        CoreferenceResolverComponent(),
        EntityExtractorComponent(),
        CausalRelationExtractorComponent(),
        ModalityFilterComponent()
    ]
    
    # 3. Execute Pipeline
    for component in pipeline:
        context = component.process(context)
        
    # 4. Export to XML
    xml_root = KnowledgeGraphXMLGenerator.generate(context)
    tree = ET.ElementTree(xml_root)
    ET.indent(tree, space="  ")
    
    # Print Output
    print(ET.tostring(xml_root, encoding="utf-8").decode("utf-8"))
