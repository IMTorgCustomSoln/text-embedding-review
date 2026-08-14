"""
Docstring
"""

import json

def load_jsonl(filepath):
    """Loads a JSONL file into a list of Python dictionaries.
    
    Usage:
        recoreds = utils.load_jsonl('./tests/samples/arguments_meta.jsonl)
    """
    data = []
    with open(filepath, 'r') as f:
        obj = json.load(f)
        data.extend(obj['records'])
    return data



import html2text

def remove_non_utf8_and_html(text_string):
    """
    Encodes a string to utf-8 and decodes it back, ignoring non-utf-8 characters.

    Args:
        text_string: The original string which may contain non-utf-8 characters.

    Returns:
        A new string with all invalid utf-8 characters removed.
    """
    # Encode the string to a bytes object using 'utf-8' and ignoring errors
    encoded_bytes = text_string.encode('utf-8', 'ignore')
    # Decode the bytes object back to a clean string
    clean_string = encoded_bytes.decode('utf-8')
    markdown_text = html2text.html2text(clean_string)
    return markdown_text


import re
import string

def clean_string_regex(text):
    """
    Docstring for clean_string_regex

    :param text: Description

    Usage:
        input_string = "Hello, World! 123 @Python$ has #some* special characters & punctuation."
        output_string = clean_string_regex(input_string)
        print(output_string)
        # Output: Hello, World! 123 Python has some special characters & punctuation.
    Note:
        * Define the characers you wnat to keep
        * This includes alphanumeric, whitespace, and a common set of punctuation
        * Note: the hypen needs an escape character or careful placement within the set
    """
    pattern = r'[^a-zA-Z0-9\s.,!?;:"\'\-&\$]'
    cleaned_text = re.sub(pattern, '', text)
    return cleaned_text


def keep_only_punctuation_and_parentheses(text):
    punctuation_to_keep = string.punctuation
    pattern = f'[{re.escape(punctuation_to_keep)}]'
    negated_pattern = f'[^{re.escape(punctuation_to_keep)}]'
    cleaned_text = re.sub(negated_pattern, '', text)
    return cleaned_text


def clean_string_except_punct(text, remove_new_lines=False):
    text = remove_non_utf8_and_html(text)
    text = clean_string_regex(text)
    #text = keep_only_punctuation_and_parentheses(text)
    if remove_new_lines:
        text = re.sub(r'\n+', '\n', text)
        text = text.replace('\n', ' ').strip()
    if len(text) <= 1:
        pass
    return text


import spacy
nlp = spacy.load("en_core_web_sm")
import nltk
def split_text_into_sentences(text, min_sentences=1, return_index=False):
    """Split text str into list of sentences.
    
    
    Usage:
        text = ???TODO
    """
    doc = nlp(text)
    char_splitters = ['.', ',', ';']
    idx = 0
    sents = text.split(char_splitters[idx])
    while len(sents) < min_sentences:
        char = char_splitters[idx]
        #spacy
        sents = [sent.text.strip() for sent in doc.sents]
        #nltk
        if len(sents) < min_sentences:
            sents = nltk.sent_tokenize(text)
        #naive
        if len(sents) < min_sentences and text.count(char) >= min_sentences:
            sents = text.split(char)
        idx += 1
    clean_sents = [clean_string_except_punct(sent) for sent in sents]
    clean_sents_with_missing_removed = [sent for sent in clean_sents if (sent != None) and (sent != '')]
    if return_index:
        return [(idx, sent) for idx, sent in enumerate(clean_sents_with_missing_removed)]
    return clean_sents_with_missing_removed


def get_tokens_from_text(text):
    doc = nlp(text)
    return [token.text for token in doc]


from fpdf import FPDF

def export_text_to_pdf(text_string, output_filename="output.pdf"):
    """
    Exports a given text string to a PDF file.

    Args:
        text_string (str):
        output_filename (str)
    """
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.add_page()
    pdf.set_font("Arial", size=8)
    pdf.multi_cell(0, 6, txt=text_string, align="L")
    try:
        pdf.output(output_filename)
        print(f"Successfully generated PDF: {output_filename}")
    except Exception as e:
        print(f"An error occurred: {e}")
    return True


import fitz

def combine_pdf_files(pdf_files, filepath):
    """
    Docstring
    """
    output_doc = fitz.open()
    for filename in pdf_files:
        source_doc = fitz.open(filename)
        try:
            output_doc.insert_pdf(source_doc)
            source_doc.close()
        except Exception as e:
            print(e)
            print(filename)
    output_doc.save(filepath)
    output_doc.close()
    print("PDF files merged successfully into `merged_output.pdf`")
    return True





import ollama
import numpy as np

def calculate_cosine(model_name, text1, text2):
    """
    Docstring

    """
    vec1 = np.array( ollama.embed(model=model_name, input=text1)['embeddings'] )
    vec2 = np.array( ollama.embed(model=model_name, input=text2)['embeddings'] )
    dot_product = np.dot(vec1, vec2.T)
    norm1 = np.linalg.norm(vec1, axis=1)[:, np.newaxis]   # (M, 1)
    norm2 = np.linalg.norm(vec2, axis=1)[np.newaxis, :]   # (1, N)
    cosine_similarity = dot_product / (norm1 * norm2)
    cosine_distance = 1 - cosine_similarity
    result = {
        'sim': cosine_similarity,
        'dist': cosine_distance
    }
    return result

def get_similarity_comparison_across_sentences_in_text(text, model_name):
    """
    Docstring
    """
    result = {
        'sents': [],
        'scores': {}
    }
    sents_with_index = split_text_into_sentences(text, return_index=True)
    result['sents'] = sents_with_index
    processed = {}
    for i, sent_i in sents_with_index:
        for j, sent_j in sents_with_index:
            key = f'{i}-{j}'
            contra_key = f'{j}-{i}'
            if (i != j) and (key not in processed) and (contra_key not in processed):
                processed[key] = calculate_cosine(model_name, sent_i, sent_j)['sim']
    result['scores'] = processed
    return result

def get_most_relevant_item_of_text_list(embedding, target_text, comparison_lst, mode='sim'):
    """Compare the relevancy of text to a list of text.
    """
    sents = split_text_into_sentences(target_text)
    checks = []
    result = calculate_cosine(embedding, sents, comparison_lst)
    cosine = result['sim']
    for idx, row in enumerate(range(len(sents))):
        sent_sim = cosine[idx, :].tolist()
        v = max(sent_sim)
        k = sent_sim.index(v)
        check = {
            'idx': idx,
            'max_value': v,
            'max_premise_idx': k,
            'max_premise_sent': comparison_lst[k],
            'sent': sents[idx]
        }
        checks.append(check)
    return checks

def check_relevant_results_count(results, min_relevant_items=.90):
    """Check the number of generated conclution-premises that are relevant with their 
    corresponding correct conclusion-premises.
    """
    count_results = len(results)
    min_relevant_items_count = count_results * min_relevant_items
    check_relevant_results = []
    check_relevant_results = [item['conclusion'] for item in results]
    for item in results:
        if False in item['premise']:
            for premise in item['premise']:
                print(f'False found in {premise}')
        check_relevant_results.extend(item['premise'])
    count_trues = [item for item in check_relevant_results]
    result = len(count_trues) >= min_relevant_items_count
    return result

def check_all_expected_premises_are_found(results, num_unique_premise=3):
    """Docstring"""
    checks_all_premise_used = []
    for item in results:
        used_premise_ids = []
        for premise in item['premise_text']:
            used_premise_ids.append(premise['max_premise_idx'])
        unique_used_premise_ids = list(set(used_premise_ids))
        check = len(unique_used_premise_ids) <= num_unique_premise
        checks_all_premise_used.append(check)
    result = all(checks_all_premise_used) == True
    return result