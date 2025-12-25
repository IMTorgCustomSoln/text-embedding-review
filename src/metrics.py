import torch
from torch.nn.functional import cosine_similarity

import pandas as pd
from plotnine import ggplot, aes, geom_point, labs, theme_minimal, ylim, xlim

import datetime as dt


def get_sequential_cosine_similarity_between_embeddings(embedding_list):
    """
    Get cosine similarity between sequential text embeddings in a list
    
    :param embedding_list: list of embeddings
    """

    similarity_list = []
    for idx, embedding1 in enumerate(embedding_list):
        if not idx < (len(embedding_list) - 1):
            break
        embedding2 = embedding_list[idx+1]
        similarity = cosine_similarity(embedding1, embedding2, dim=1)
        similarity_list.append(float(similarity))
    return similarity_list


def create_similarity_graph(similarities, filename=None):
    """
    Docstring for create_similarity_graph
    
    :param similarities: Description
    """
    if not filename:
        filename = f'{dt.datetime.now()}.png' 
    data = pd.DataFrame(similarities)
    data.reset_index(inplace=True)
    data_stack = pd.melt(data, id_vars=['index'], value_vars=data.columns[1:] )
    scatter_plot = (
        ggplot(data_stack, aes(x='index', y='value', color='variable')) + 
        geom_point() + #color='steelblue', size=3) +
        labs(x='Index', y='Value', title='Time Series Scatter Plot') +
        ylim(-1, 1) +
        xlim(0, 20) + 
        theme_minimal()
    )
    try:
        scatter_plot.save(
            filename=filename,
            dpi=300,                      # Resolution in dots per inch
            verbose=False                 # Suppress extra output
        )
        print("Plot saved successfully")
    except Exception as e:
        print(f"Error saving plot: {e}")
    return True