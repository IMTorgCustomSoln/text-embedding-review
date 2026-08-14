from src.embeddings.doc import create_text_document

def test_create_text_document():
    check = create_text_document()
    assert check == True