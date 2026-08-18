"""
Docstring
"""

from dotenv import load_dotenv
import logzero
from logzero import logger

from pathlib import Path
import yaml
import json
import os

# configs
config_path = "./config_output.yml"
model_path = "./config_env.json"

# workspace
dir_logging = Path("./logs/process.log")
dir_intermediate_results = Path("./logs/")
dir_final_results = Path("./logs/")

# logging
logzero.loglevel(logzero.INFO)
logzero.logfile(dir_logging, maxBytes=1000000, backupCount=3)
logger.info("logger created, constants initialized")


# intermediate results
def log_data(data_dict, filename, dir_intermediate_results=dir_intermediate_results):
    filepath = Path(dir_intermediate_results) / filename
    if filepath.is_file():
        filepath = f"{filepath}_1"
    with open(filepath, "w") as f:
        json.dump(data_dict, f, indent=4)
    logger.info("data saved")


def load_log_data(save_filepath):
    with open(save_filepath, "r") as f:
        content = json.load(f)
    return content


# system var
def load_config(config_path=config_path, model_path=model_path):
    """
    Loads configuration from a YAML file.
    """
    # loading files
    try:
        with open(config_path, "r") as stream:
            # use safe_load to load the YAML content securely
            config = yaml.safe_load(stream)
        with open(model_path, "r") as f:
            content = json.load(f)
        config["model_ids"] = content["models"]
        config["endpoints"] = content["environ"]["endpoints"]
        return config
    except FileNotFoundError:
        print(f"Error: The configuration file '{config_path}' was not found.")
        return None
    except yaml.YAMLError as exc:
        print(f"Error parsing YAML file: {exc}")
        return None


def get_environment():
    """
    Docstring
    """
    # load env vars from .env
    load_dotenv()
    assert os.environ["API_DATA_GOV"]
    assert os.environ["OLLAMA_HOST"]

    # load config selections
    config = load_config()

    # perform checks
    assert "model_ids" in config.keys()
    assert len(config["register_document_id_list"]) > 0
    assert len(config["report_format"]) > 0

    return config
