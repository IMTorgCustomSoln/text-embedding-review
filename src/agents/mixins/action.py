from src import config_env

config = config_env.get_environment()
from src import utils

import ollama
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer  # , pipeline

torch.random.manual_seed(0)

import nltk
# nltk.download('punkt')

from langchain_ollama import ChatOllama
import language_tool_python
from language_tool_python.utils import classify_matches

lang_tool = language_tool_python.LanguageTool("en-US")


# Action Mixins


class ActionMixin:

    def set_model(self, model):
        self.model = model

    def get_model(self):
        return self.model

    def run(self):
        pass


class DbQueryMixin(ActionMixin):

    def connect(self):
        pass


from modules.model_ensemble.TextClassifier import TextClassifier
from modules.model_ensemble.Model import BinaryClassKeyWordModel, ClassificationModel
from modules.model_ensemble.Coordinator import SimplePassThruCoord, FirstHitCoord
from modules.model_ensemble.utils import load_txt

from pathlib import Path

config_data_dir = {
    "TRAINING_DATA_DIR": {
        "model_topic": {
            "template1": Path("./models_data/template1"),
            "template2": Path("./models_data/template2"),
            "complaints": Path("./models_data/complaints"),
        }
    }
}


class TextClassifierMixin(ActionMixin):

    def set_model(self, model_data_dir):
        model_name1 = model_data_dir
        model1 = BinaryClassKeyWordModel(
            model_name1,
            config_data_dir["TRAINING_DATA_DIR"]["model_topic"][model_name1],
        )
        model2 = ClassificationModel(
            model_name1,
            config_data_dir["TRAINING_DATA_DIR"]["model_topic"][model_name1],
        )
        coord = FirstHitCoord()
        tc = TextClassifier(
            name="model_topic",
            config=config_data_dir,
            models=[model1, model2],
            coordinator=coord,
        )
        return super().set_model(tc)

    def _validate_models_input(self):
        tc = self.get_model()
        checks = tc.validate_models_input()
        # assert all(checks.values()) == True
        return checks

    def _finetune_models(self):
        tc = self.get_model()
        checks = tc.validate_models_input()
        return checks

    def _run(self, text):
        tc = self.get_model()
        results = tc.run(text)
        return results


class LmActionMixin(ActionMixin):

    def _pull_model(self):
        try:
            current_digest = ''
            for progress in ollama.pull(self.model, stream=True):
                status = progress.get('status', '')
                digest = progress.get('digest', '')
                if digest != current_digest:
                    print(f'\n{status} {digest[:12] if digest else ""}', end='')
                    current_digest = digest
                else:
                    print(".", end="", flush=True)
            print("\nDownload complete!")
        except ollama.RequestError as e:
            raise e
        
    def _model_is_available(self):
        local_models = ollama.list()
        model_tags = [model['model'] for model in local_models['models']]
        return self.model in model_tags
        
    def _chat(self, messages, fix_output=False, think=False, verbose=False):
        """
        Call the ollama.chat and parse out the extraneous
        stuff from the response
        TODO:clean-up this mess
         - logging
         - ~~model-specific encapsulation~~
         - ~~model-specific output formatting~~
        """
        # configs
        default_kwargs = {"stream": False}
        default_options = {"think": False, "temperature": 0.0}
        model_map = {
            "tinyllama:latest": {
                "tag": "llama",
                "kwargs": default_kwargs,
                "options": default_options,
                "fix_output": self._fix_llama_output,
            },
            "llama3.2:latest": {
                "tag": "llama",
                "kwargs": default_kwargs,
                "options": default_options,
                "fix_output": self._fix_llama_output,
            },
            "phi4-mini-reasoning:latest": {
                "tag": "phi",
                "kwargs": default_kwargs,
                "options": default_options,
                "fix_output": self._fix_phi_output,
            },
            "GandalfBaum/llama3.2-claude3.7:latest": {
                "tag": "claude",
                "kwargs": default_kwargs,
                "options": default_options,
                "fix_output": self._fix_claude_output,
            },
        }
        # run model
        response_full = ""
        response_fixed = ""
        if think:
            model_map[self.model]["kwargs"]["stream"] = True
            model_map[self.model]["options"]["think"] = True
            for part in ollama.chat(
                model=self.model,
                messages=messages,
                options=model_map[self.model]["options"],
                **model_map[self.model]["kwargs"],
            ):
                response_part = part["message"]["content"]
                if verbose:
                    print(response_part, end="", flush=True)
                response_full += response_part
                response_full.append(response_part)
        else:
            if self.model == "test_model":
                response_fixed = "This is the response from the LM."
            else:
                llm = ChatOllama(
                    model=self.model,
                    options=model_map[self.model]["options"],
                    **model_map[self.model]["kwargs"],
                )
                # alternative method to disable thinking using extra parameters
                llm_no_think = llm.bind(reasoning=False)
                response_full = llm_no_think.invoke(messages)
                response_fixed = response_full.content
                if fix_output:
                    response_fixed = model_map[self.model]["fix_output"](
                        response_full.content
                    )
        response_statement = self._prepare_output(response_fixed)
        # TODO:run above^^^ in loop while these are False and < max_iterations
        # else: fail with logging
        return response_statement

    def _fix_llama_output(self, response_text):
        result = ''
        idx = 1
        sent_lst = response_text.split('.')
        while len(result) < 5:
            final_sent = sent_lst[len(sent_lst)-idx] + result
            result = final_sent.replace('\n','')
            idx += 1
        return result

    def _fix_phi_output(self, response_text):
        tag1 = "text\\"
        tag2 = "\\boxed{"
        if tag2 in response_text:
            result = response_text.split(tag2)[1]
        elif tag1 in response_text:
            result = response_text.split(tag1)[1]
        else:
            print("ERROR - neither tag found")
            result = response_text
        return result

    def _fix_claude_output(self, response_text):
        text = response_text.split(".\n")
        final_sentence = "".join(text[(len(text) - 1) :])
        return final_sentence

    def _prepare_output(self, response_text):
        clean_text = utils.clean_string_except_punct(response_text)
        return clean_text

    def _set_prompt_messages(self):
        pass

    def _reset_messages(self):
        self.messages = []

    def _run_checks(self, response):
        """Basic checks for an acceptable output."""
        tokens = nltk.word_tokenize(response)
        checks = {}
        checks["check1"] = len(tokens) > 30
        checks["check2"] = len(tokens) < 10000
        matches = lang_tool.check(response)
        status = classify_matches(matches)
        checks["check3"] = True if status.CORRECT == "correct" else False
        return all(list(checks.items()))

    def _run_guardrails(self):
        """Guardrails include how the response relates to the prompt and source text."""
        """
        check3 = []
        for 
        cosine = utils.calculate_cosine(config['model_ids']['embedings'][0], response, sample_text)
        """
        pass
