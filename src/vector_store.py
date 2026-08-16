from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


class VectorStore:

    def __init__(self):

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    def create_vector_store(self, chunks):

        db = FAISS.from_texts(
            texts=chunks,
            embedding=self.embeddings
        )

        return db

    def get_retriever(self, db):

        return db.as_retriever(
            search_kwargs={
                "k": 3
            }
        )