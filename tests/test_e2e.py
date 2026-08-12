
from src.embeddings.workflow import workflow


def test_main():
    check = workflow()
    assert check == True