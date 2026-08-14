"""

Maintains the following classes:
* Doc
* NprDoc
"""

from src import utils

import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import triplet_extract

import spacy

from pathlib import Path
import re


nlp = spacy.load("en_core_web_sm")



class Doc:

    format_styles = ['Singlet', 'SingletPointArgument', 'MultiPointArgument', 'QandA']

    def __init__(self, filepath=None):
        self._is_loaded = False
        if filepath:
            self.filepath = Path(filepath) if type(filepath)!=Path else filepath
            self.name = self.filepath.stem
        else:
            self.filepath = filepath
            self.name = None
        self.pages = {}
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            length_function=len,
            #separators=[''],
            is_separator_regex=False
        )
        self.section_conclusion_premise = {}
        self.available_sections = {
            'header': False,
            'comment': False,
            'attachments': False
        }
        self.format_sections = {}
        self._style_mapping = {
            'Singlet': self._check_text_is_singlet,
            'SinglePointArgument': self._check_text_for_paragraphs,
            'MultiPointArgument': self._check_text_for_itemized_list,
            'QandA': self._check_text_for_itemized_questions
        }

    # class methods
    def _check_text_is_singlet(self, text, get_matches=False):
        if get_matches:
            return (0, text[:3])
        return True

    def _check_text_for_paragraphs(self, text, get_matches=False):
        """
        Docstring for _check_text_for_paragraphs
        """
        pattern = re.compile(r"[\n\r](?:[ \t\r\f\v]*[\n\r])*")
        if get_matches:
            matches = pattern.finditer(text)
            match_lst = [
                (item.start(), item.group())
                for item in matches
                #if len(utils.clean_string_except_punct(item.group(), remove_new_lines=True)) <=3
            ]
            return match_lst
        match = pattern.search(text)
        return bool(match)

    def _check_text_for_itemized_list(self, text, get_matches=False):
        """
        Checks if a text string contains lines that look like a numbered list item.
        """
        pattern = re.compile(r"(?<![^\n])(?:[0-9]+|[a-zA-Z]|[IVXLCDM]+)[\.\)]\s+")
        if get_matches:
            matches = pattern.finditer(text)
            #breakpoint
            match_lst = [
                (item.start(), item.group())
                for item in matches
                if len(utils.clean_string_except_punct(item.group(), remove_new_lines=True)) <= 3
                ]
            return match_lst
        match = pattern.search(text)
        return bool(match)
        
    def _check_text_for_itemized_questions(self, text, get_matches=False):
        pattern = re.compile(r"Question (?<![^\n])(?:[0-9]+|[a-zA-Z]|[IVXLCDM]+)[\.\)]\s+")
        if get_matches:
            matches = pattern.finditer(text)
            #breakpoint
            match_lst = [
                (item.start(), item.group())
                for item in matches
                if len(utils.clean_string_except_punct(item.group(), remove_new_lines=True)) <= 3
                ]
            return match_lst
        match = pattern.search(text)
        return bool(match)

    def _get_format_style(self):
        text = self.get_text()
        check_list = self._check_text_for_itemized_list(text)
        if not check_list and len(self.pages.keys()) == 1:
            style = self.format_styles[0]
        elif not check_list and len(self.pages.keys()) > 1:
            style = self.format_styles[1]
        elif check_list:
            style = self.format_styles[2]
        else:
            style = self.format_styles[3]
        return style


    # object methods
    def _read_pages_by_linecount(self, filename, lines_per_page=50):
        """"Read-in .txt file into pages by linecount.
        
        Note: after lines exceed `lines_per_page` a new page begins
        """
        with open(filename, 'r') as f:
            page_content = []
            for line_num, line in enumerate(f, 1):
                page_content.append(line.strip())
                if line_num % lines_per_page == 0:
                    # Yield the complete page and reset the buffer
                    yield ' '.join(page_content)
                    page_content = []
            # Yield any remaining lines as the last page
            if page_content:
                yield ' '.join(page_content)

    def _get_section_headers_by_page(self, format_style):
        page_headers = {}
        section_idx = 0
        for page_idx, page_text in self.pages.items():
            matches = self._style_mapping[format_style](text=page_text, get_matches=True)
            if len(matches) == 0 and page_idx >= 0:
                #current page, no sections
                section_text = page_text
                section_idx += 1
                section_key = f'section-{section_idx}'
                page_headers[section_key] = {
                    'page_idx': [page_idx],
                    'str_idx': 0,
                    'header': section_text[:100],
                    'text': section_text
                }
        for match_idx, match in enumerate(matches):
            #append to previous page, section text continued
            if page_idx > 0 and match_idx == 0 and int(match[0]) > 0:
                section_key = f'section{section_idx}'
                page_headers[section_key]['page_idx'].append(page_idx)
                page_headers[section_key]['text'] += page_text[:match[0]]
            #current page sections
            next_match = matches[match_idx+1] if match_idx+1 < len(matches) else (len(page_text), None)
            section_text = page_text[match[0]: next_match[0]]
            section_idx += 1
            section_key = f'section-{section_idx}'
            page_headers[section_key] = {
                'page_idx': [page_idx],
                'str_idx': match[0],
                'header': match[1],
                'text': section_text
            }
        self.available_sections['attachments'] = True
        return page_headers

    def _get_format_sections(self):
        page_text = self.get_text()  #this or the dict[page] = text???
        text_sections = []
        default = 'section-'
        format_sections = {}
        #Singleton
        if self.format_style == self.format_styles[0]:
            key = default + '1'
            format_sections[key] = page_text
        #SinglePointArgument
        elif self.format_style == self.format_styles[1]:
            page_headers = self._get_section_headers_by_page(self.format_style)
            text_sections = page_headers
            for key, value in text_sections.items():
                format_sections[key] = value['text']
        #MultiPointArgument
        elif self.format_style == self.format_styles[2]:
            page_headers = self._get_section_headers_by_page(self.format_style)
            text_sections = page_headers
            for key, value in text_sections.items():
                format_sections[key] = value['text']
        #TODO: else:
        #...
        return format_sections

    def _get_linguistic_graph(self):
        return True

    def load(self, text=None, pages=[0], get_format_pages=True):
        """Loads text into pages.
        """
        #TODO:this is done for ._get_format_style(), but re-look at this
        def clean_string_except_punct(text):
            return text

        #checks
        if not (self.filepath or text):
            raise Exception(f'neither filepath nor text is available')
        for page in pages:
            assert type(page)==int
        #process
        if text:
            for page in pages:
                self.pages[page] = clean_string_except_punct(text)
        elif self.filepath:
            if self.filepath.suffix == '.txt':
                for page_idx, text in enumerate(self._read_pages_by_linecount(self.filepath)):
                    self.pages[page_idx] = clean_string_except_punct(text)
            elif self.filepath.suffix == '.pdf':
                with fitz.open(self.filepath) as f:
                    for page_num, page in enumerate(f):
                        text = page.get_text("text")
                        self.pages[page_num] = clean_string_except_punct(text)
            else:
                raise Exception(f'filepath not correct suffix')
        else:
            pass
        #format style
        if self.pages and get_format_pages:
            self.format_style = self._get_format_style()
            self.format_sections = self._get_format_sections()
            self.ling_graph = self._get_linguistic_graph()
        #TODO:
        # load doc as chunks into db, return reference for each
        # def get_embeddings() to return chunk-embeddings from db
        self._is_loaded = True


    def get_text(self, pages=[]):
        #TODO:adapt for page-by-page extract
        all_text = ''
        if len(pages)==0:
            for page, text in self.pages.items():
                all_text += text
        else:
            for page in pages:
                all_text += self.pages[page]
        return all_text

    def get_triples(self, pages=[]):
        """Get subject-verb-object triples."""
        text = self.get_text(pages)
        triplets = triplet_extract.extract(text)
        return triplets






    def to_textfile(self, filepath):
        """Save document text to file."""
        content = self.get_text()
        if Path(filepath).is_file():
            raise Exception(f'file currently exists')
        if not Path(filepath).parent.is_dir():
            raise Exception(f'parent direction does not exist')
        try:
            with open(filepath, 'w') as f:
                f.write(content)
            return True
        except IOError as e:
            print(f"As error occurred: {e}")
            return False

    def get_sections(self, sections=[]):
        if len(sections)==0:
            sections = self.format_sections
        for id, text in self.format_sections.items():
            if id in sections:
                yield (id, text)

    def get_section_headers(self, number_of_tokens=10, display=False):
        headers = []
        for key, item in self.format_sections.items():
            hdr = ''
            for token in nlp(item)[:number_of_tokens]:
                hdr += token.text_with_ws
            hdr = re.sub(r"\n+", "\n", hdr)
            hdr = re.sub(r"\n+", " ", hdr)
            hdr = re.sub(r"\s+", " ", hdr)
            hdr = hdr.strip()
            headers.append((key, hdr))
        if display:
            [print(v) for k,v in headers]
        return headers

    #TODO:add to new class NprDoc
    def get_section_conclusion_premise(self):
        for k,v in self.section_conclusion_premise.items():
            yield (k,v)

    def generate_chunks_from_page(self, page_select=None):
        #TODO: generate chunks from arbitrary items: pages, format_sections, etc.
        if not page_select:
            for page, text in self.pages.items():
                if len(text) > self.text_splitter._chunk_size:
                    for idx, chunk in enumerate(self.text_splitter.split_text(text)):
                        document = Document(
                            page_content=chunk,
                            metadata={"idx": idx, "page": page, "filepath": self.filepath, "name": self.name}
                        )
                        yield document
                else:
                    document = Document(
                        page_content=text,
                        metadata={"idx": 0, "page": page, "filepath": self.filepath, "name": self.name}
                    )
                    yield document






class NprDoc(Doc):

    def __init__(self, filepath=None):
        super.__init__(self, filepath=filepath)
        self.format_style = None
        self.header = {
            'document_id': '',      #OCC-2025-0174-0004
            'submitted_by': '',     #Citizens Rulemaking Alliance
            'type': '',             #Public
            'submission_withdrawn': '',     #False
            'last_modified_date': '',       #2025-11-18T07:48:17Z
            'posted_data': '',              #2025-11-17T05:00:00Z
            'url': '',                      #https://api.regulations.gov/v4/comments/OCC-2025-0174-0004
            'api_pull_data': '',            #2026-02-17 15:01:42
        }

    def _get_section_headers_by_page(self, format_style):
        page_headers = {}
        section_idx = 0
        for page_idx, page_text in self.pages.items():
            #header
            if page_idx == 0:
                parts = page_text.replace('---- HEADER ----\n','').split('\n')
                self.header = {
                    'document_id': parts[0].split(":")[1].strip(),
                    'submitted_by': parts[1].split(":")[1].strip(),
                    'type': parts[2].split(":")[1].strip(),
                    'submission_withdrawn': parts[3].split(":")[1].strip(),
                    'last_modified_date': parts[4].split(":")[1].strip(),
                    'posted_data': parts[5].split(":")[1].strip(),
                    'url': parts[6].split(":")[1].strip(),
                    'api_pull_data': parts[7].split(":")[1].strip(),
                }
                self.available_sections['header'] = True
                continue
            #comment
            if page_idx == 1 or (page_idx>1 and not self.available_sections['comment']):
                if len(page_text) < 100:
                    pass
                elif '------------ END COMMENT --------------' in page_text:
                    section_text = page_text
                    page_headers['comment-0'] = {
                        'page_idx': [page_idx],
                        'str_idx': None,
                        'header': None,
                        'text': section_text
                    }
                #TODO:elif <comment is multiple pages OR there is no attachment>
                self.available_sections['comment'] = True
                continue
            #attachmet
            # (TODO:could there be multiple attachments ???)
            #breakpoint()
            matches = self._style_mapping[format_style](text=page_text, get_matches=True)
            if len(matches) == 0 and page_idx >=2:
                #current page, no section
                section_text = page_text
                section_idx += 1
                section_key = f'section-{section_idx}'
                page_headers[section_key] = {
                    'page_idx': [page_idx],
                    'str_idx': 0,
                    'header': section_text[:100],
                    'text': section_text
                }
            for match_idx, match in enumerate(matches):
                #append to previous page, section text continued
                if page_idx >2 and match_idx == 0 and int(match[0]) > 0:
                    section_key = f'section-{section_idx}'
                    page_headers[section_key]['page_idx'].append(page_idx)
                    page_headers[section_key]['text'] += page_text[:match[0]]
                #current page sections
                next_match = matches[match_idx+1] if match_idx+1 < len(matches) else (len(page_text), None)
                section_text = page_text[match[0]: next_match[0]]
                section_idx += 1
                section_key = f'section-{section_idx}'
                page_headers[section_key] = {
                    'page_idx': [page_idx],
                    'str_idx': match[0],
                    'header': match[1],
                    'text': section_text
                    }
            self.available_sections['attachments'] = True
        return page_headers

