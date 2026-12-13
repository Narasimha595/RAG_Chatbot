from config import (
    DATASET_PATH,
    TOP_K,
    SIMILARITY_THRESHOLD
)

from rag.data_loader import load_dataset
from rag.embeddings import create_embeddings, embed_query
from rag.vector_store import VectorStore


class Retriever:

    def __init__(self, file_path=DATASET_PATH):

        # Load and clean dataset
        self.df = load_dataset(file_path)

        # Prepare documents
        documents = self.df["document"].tolist()

        # Generate embeddings
        embeddings = create_embeddings(documents)

        # Create vector database
        self.vector_store = VectorStore()

        self.vector_store.build_index(
            embeddings,
            self.df
        )

    def retrieve(self, question, top_k=TOP_K):

        question = question.strip()

        if not question:
            return []

        # Convert user question into embedding
        query_embedding = embed_query(question)

        # Retrieve relevant records
        results = self.vector_store.search(
            query_embedding,
            top_k
        )

        # Remove low-relevance records
        filtered_results = [
            result
            for result in results
            if result["score"] >= SIMILARITY_THRESHOLD
        ]

        return filtered_results

    def get_context(self, results):

        context_parts = []

        for result in results:

            context_parts.append(
                f"Source ID: {result['id']}\n"
                f"Category: {result['category']}\n"
                f"Question: {result['question']}\n"
                f"Answer: {result['answer']}"
            )

        return "\n\n".join(context_parts)