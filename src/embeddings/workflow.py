from .pooling import (
    attention_pooling,
    static_word_aggregation
)
from .metrics import (
    get_sequential_cosine_similarity_between_embeddings, 
    create_similarity_graph
)
from ..doc import Doc

from pathlib import Path
import pickle



pooling_method_mapping = {
    'attention_pooled_embeddings': attention_pooling,
    'static_word_aggregation': static_word_aggregation
}



def workflow():
    fp = Path() / 'docs/sample'
    output_path = Path('./tests/out')
    output_path.mkdir(parents=True, exist_ok=True)
    doc_list = [Doc(item) for item in fp.iterdir() if (item.is_file() == True) and item.stem != '.DS_Store']
    for doc in doc_list[:1]:
        text_list = doc.get_text_items(selected_page=0)
        filename = f"{output_path / doc.get_metadata()['filename']}.pkl"
        embeddings = {}
        similarity_metrics = {}
        if Path(filename).is_file():
            with open(filename, 'rb') as file:
                embeddings = pickle.load(file) 
        else:
            for key, method in pooling_method_mapping.items():
                embeddings[key] = method(text_list)
            with open(filename, 'wb') as file:
                pickle.dump(embeddings, file)
        filename = f"{output_path / doc.get_metadata()['filename']}.png"
        for method in embeddings.keys():
            similarity_metrics[method] = get_sequential_cosine_similarity_between_embeddings(embeddings[method])
        create_similarity_graph(similarity_metrics, filename)
    return True
