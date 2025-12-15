from pypdf import PdfReader
from wtpsplit import SaT
from wonderwords import RandomSentence
from fpdf import FPDF

from pathlib import Path


sat = SaT("sat-3l")

class Doc:
    def __init__(self, filepath):
        filepath = Path(filepath)
        reader = PdfReader(filepath)
        metadata = {}
        metadata['filepath'] = filepath
        metadata['filename'] = filepath.stem
        metadata['page_count'] = len(reader.pages)
        self.metadata = metadata
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            pages.append(text)
        self.pages = pages

    def get_metadata(self):
        return self.metadata
    
    def get_text_items(self, selected_page=None):
        pages = []
        text = []
        if selected_page:
            pages.append(self.pages[selected_page])
        else:
            pages = self.pages
        for page in pages:
            clean_page = clean_text(page)
            sentences = [sent for sent in sat.split(clean_page) if len(sent) > 0]
            text.extend(sentences)
        return text


import re

def clean_text(text: str) -> str:
    """
    Remove all ASCII characters (codes 0-127) from the given text.
    
    Args:
        text (str): Input string.
    Returns:
        str: String with ASCII characters removed.
    """
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")
    
    # Regex: match ASCII characters (\x00-\x7F) and remove them
    no_ascii_text = re.sub(r'[\x00-\x7F]+', '', text)
    no_new_lines = no_ascii_text.replace('\n',' ')
    cleaned_text = re.sub(r"\s+", "", no_new_lines)
    return cleaned_text





def create_text_document(text_length=50):
    """
    Docstring for create_text_document
    
    :param text_length: Description
    """
    sentences = []
    idx = 0
    while idx < text_length:
        s = RandomSentence()
        sentences.append(s.sentence())
        idx += 1
    check = create_pdf(sentences) 
    return check
    

def create_pdf(sentences):
    """
    Docstring for create_pdf
    
    :param sentences: Description
    """
    filename = f"./tests/out/example-{len(sentences)}_sent.pdf"
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    text_content = '  '.join(sentences)
    #add the text using multi_cell for line breaks
    #parameters: width, height, text, border, line positioning, alignment
    pdf.multi_cell(0, 10, txt=text_content)
    #you can also add text line by line using .cell()
    # for line in text_lines:
    #     pdf.cell(0, 5, txt=line, ln=1) # ln=1 indicates a line break
    #save the PDF file
    pdf.output(filename)
    return True