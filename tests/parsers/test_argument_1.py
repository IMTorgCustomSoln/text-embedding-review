"""
Docstring
"""

from src.agents.parsers.argument import ArgumentParser
from src.doc import Doc
from src import utils
from src import config_env

config = config_env.get_environment()


message_system = {
    "role": "system",
    "content": (
        f"You are a highly-trained expert reviewing statements for their logical consistency.  Your final sentence contains your answer.\n\n"
    ),
}
message_prompt = {
    "role": "user",
    "content": (
        f"Think through this argument step-by-step to determine its validity:\n\n"
        f"1. A is true.\n\n"
        f"2. If A is true, then B must be false.\n\n"
        f"3. If B is false, then C must be true.\n\n"
        f"4. If C is true, then D must be false.\n\n"
        f"5. If D is false, then A must be false.\n\n"
    ),
}


def test_model_logical_consistency():
    model_id = config["model_ids"]["value"][1]
    #model_id = config["model_ids"]["tiny"][1]
    #model_id = config["model_ids"]["test"][0]
    correct_conclusion = (
        "There is a logical contradiction or circular reasoning in these statements that make the argument invalid."
    )
    messages = []
    message_prompt["content"]
    messages.extend([message_system, message_prompt])
    writer = ArgumentParser(model_id)
    assert writer._model_is_available()
    response1 = writer._chat(messages, fix_output=True)
    cosine = utils.calculate_cosine(
        config["model_ids"]["embeddings"][0], response1, correct_conclusion
    )
    result = cosine["sim"] > 0.70
    assert result == True


def test_argument_parser():
    #model_id = config["model_ids"]["best-llm"][0]
    model_id = config["model_ids"]["value"][1]
    correct_conclusion = "A cannot be both true and false at the same time."
    text = message_prompt["content"]
    doc = Doc()
    doc.load(text)
    writer = ArgumentParser(model_id, [doc])
    assert writer._model_is_available()
    response2 = writer.run()
    cosine = utils.calculate_cosine(
        config["model_ids"]["embeddings"][0],
        response2["conclusion"],
        correct_conclusion,
    )
    result = cosine["sim"] > 0.70
    assert result == True
    num_premise = 3
    sents = utils.split_text_into_sentences(response2["premise"], num_premise)
    assert len(sents) >= num_premise
