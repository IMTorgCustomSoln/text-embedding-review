from .pooling import attention_pooling
from .metrics import (
    get_sequential_cosine_similarity_between_embeddings, 
    create_similarity_graph
)
from .doc import Doc

from pathlib import Path
import pickle


def workflow():
    fp = Path() / 'docs/sample'
    output_path = Path('./tests/out')
    output_path.mkdir(parents=True, exist_ok=True)
    doc_list = [Doc(item) for item in fp.iterdir() if (item.is_file() == True) and item.stem != '.DS_Store']
    for doc in doc_list:
        text_list = doc.get_text_items(selected_page=0)
        filename = f"{output_path / doc.get_metadata()['filename']}.pkl"
        if Path(filename).is_file():
            with open(filename, 'rb') as file:
                embedding_list = pickle.load(file)
        else:
            embedding_list = attention_pooling(text_list)
            with open(filename, 'wb') as file:
                pickle.dump(embedding_list, file)
        similarity_metrics = get_sequential_cosine_similarity_between_embeddings(embedding_list)
        filename = f"{output_path / doc.get_metadata()['filename']}.png"
        create_similarity_graph(similarity_metrics, filename)
    return True
