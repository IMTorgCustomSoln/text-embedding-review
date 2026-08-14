"""
Primary class hierarchy for Mixins

Notes:
* typically, tests are only performed at the InstantiatedClass
* mixins methods with prefix `init_` should be called in InstantiatedClass __init__()
* each child class is dependent on the parent classes

Usage:
    InstantiatedClass(
        IngestMixins: <SingleDoc, MultiDoc>,
        DocFormatMixin: <Argument, QandA, Singlet>,
        ActionMixin: <LmXaction>, ???>,
        RoleMixin: <Logician, LegalReviewer, PassionEmpath>
        
        Agent(purpose) parent: <Parser, Writer>
        )

"""

from src import config_env
config = config_env.get_environment()



# Parent Classes

class Agent():

    def __init__(self):
        self.docs = []
        self.model = '' 
        self.prompt_boilerplate = (
            f'Return the results as plain text.\n\n'
            f'Do not return any sort of list or table or sectioning.\n\n'
            f'Do not return any sort of heading or title or document formatting.\n\n'
            #f'Output only the final response, no thinking process.'
        )

    # Ingest
    def set_docs(self, docs):
        pass

    def get_docs(self):
        pass

    def get_content(self):
        pass

    # Action
    def set_model(self, mdoel):
        pass

    def get_model(self):
        pass

    def run(self):
        pass

    # Role
    def get_system_prompts(self):
        pass

    # Instance
    def get_messages_combined_summary(self):
        pass



class Parser(Agent):
    """Collect / extract data so that (preferably) obtained text matches
    source, exactly."""

    def __init__(self):
        super().__init__()


class Writer(Agent):
    """Creating text with fidelity from sources in a structured manner and
    (possibly) adding style and other overlays.
    """

    def __init__(self):
        super().__init__()