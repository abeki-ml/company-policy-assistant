from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma


class EmbeddingModel(Embeddings):
    """Turns text into lists of numbers (embeddings) using a free local model."""

    def __init__(self):
        # Downloaded the first time (about 90 MB), then loaded from cache
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed_documents(self, texts):
        # Many texts at once -> a list of embeddings
        embeddings = self.model.encode(texts)
        return embeddings.tolist()

    def embed_query(self, text):
        # One question -> one embedding
        embedding = self.model.encode(text)
        return embedding.tolist()


class VectorStore:
    """Stores the chunks and finds the ones most similar to a question."""

    def __init__(self, embedding_model):
        # No persist_directory: everything lives in memory and is rebuilt
        # each time the service starts, so chunks are never added twice.
        self.vector_store = Chroma(
            collection_name="company_policies",
            embedding_function=embedding_model,
        )

    def add_documents(self, documents):
        self.vector_store.add_documents(documents)

    def get_retriever(self, k=5):
        # k = how many chunks to return for each question
        return self.vector_store.as_retriever(
            search_kwargs={"k": k}
        )
