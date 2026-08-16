from langchain_ollama import ChatOllama

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)

from src.prompt import prompt


class RAGPipeline:

    def __init__(self):

        self.llm = ChatOllama(
            model="llama3.2",
            temperature=0
        )

    def create_chain(self, retriever):

        # Chain that sends retrieved documents to Llama
        document_chain = create_stuff_documents_chain(
            self.llm,
            prompt
        )

        # Retrieval-Augmented Generation chain
        retrieval_chain = create_retrieval_chain(
            retriever,
            document_chain
        )

        return retrieval_chain