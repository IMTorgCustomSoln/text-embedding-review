class IngestMixin:

    def set_docs(self, docs=[]):
        for doc in docs:
            if not doc._is_loaded:
                doc.load()
            self.docs.append(doc)

    def get_docs(self):
        return self.get_docs


class SingleDocMixin(IngestMixin):

    def set_docs(self, docs=[]):
        if type(docs) != list or len(docs) > 1:
            raise Exception(
                f"writer {self.__class__.__name__} only accepts a single Doc"
            )
        super().set_docs(docs=docs)

    def get_context(self):
        doc = self.docs[0]
        contents = [chunk.page_content for chunk in doc.generate_chunks_from_page()]
        content = "".join(contents)
        return content

    def get_sections(self):
        doc = self.docs[0]
        for id, text in doc.get_sections():
            yield (doc.name, id, text)


class MultiDocMixin(IngestMixin):

    def set_docs(self, docs=[]):
        if type(docs) != list:
            raise Exception(f"writer {self.__class__.__name__} only accepts a list")
        super().set_docs(docs=docs)

    def get_sections(self):
        for doc in self.docs:
            for id, text in doc.get_sections():
                yield (doc.name, id, text)

    def get_structured_sections(self):
        for doc in self.docs:
            for k, v in doc.get_section_conclusion_premise():
                yield (doc.name, k, v)
