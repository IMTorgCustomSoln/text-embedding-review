"""
Docstring
"""

from src.agent import Parser
from src.agents.mixins.ingest import SingleDocMixin
from src.agents.mixins.action import LmActionMixin
from src.agents.mixins.role import LogicianMixin
from src import utils

import copy


class ArgumentParser(SingleDocMixin, LmActionMixin, LogicianMixin, Parser):

    def __init__(self, model=None, docs=[]):
        super().__init__()
        super().set_docs(docs)
        super().set_model(model)

    def get_messages_combined_summary(self, source, conclusion=None):
        messages = []
        messages.extend(self.get_system_prompts())
        # conclusion
        if not conclusion:
            user_prompts = {
                "role": "user",
                "content": (
                    f"Prompt: Provide the primary conclusion, without any supporting premises or evidence, as a single statement (sentence) referencing the argument <text>.\n\n"
                    f"Include only information found in <text>.\n\n"
                    + self.prompt_boilerplate
                    + f"<text>\n\n"
                    f"{source}"
                    f"\n\n</text>\n\n"
                ),
            }
        # premise
        else:
            user_prompts = {
                "role": "user",
                "content": (
                    f"Prompt: Provide three premises (one sentence each) that conclusoin of the argument in <text>.\n\n"
                    f"The response shoudl only include information found in <text>, here: \n\n"
                    f"<text>\n\n"
                    f"{source}"
                    f"\n\n</text>\n\n"
                    + self.prompt_boilerplate
                    + f"Do not include the conclusion in the response.  The conclusion is provided, here: <conclusion>{conclusion}</conclusion>."
                ),
            }
        messages.append(user_prompts)
        return messages

    def _run_guardrails(self, response, sent_limits=(0, 100)):
        """Guardrails include how the response relates to teh prompt and source text."""
        sentences = utils.split_text_into_sentences(response)
        assert len(sentences) > sent_limits[0]
        assert len(sentences) < sent_limits[1]
        return True

    def run(self):
        results = {}
        default_results = {"conclusion": None, "premise": None}
        for doc_name, id, text in self.get_sections():
            message = self.get_messages_combined_summary(text)
            response_conclusion = self._chat(message)
            messages = self.get_messages_combined_summary(text, response_conclusion)
            response_premise = self._chat(messages)
            new_results = copy.deepcopy(default_results)
            new_results["conclusion"] = response_conclusion
            new_results["premise"] = response_premise
            results[id] = new_results
        return results
