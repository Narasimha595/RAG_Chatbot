import faiss
import numpy as np


class VectorStore:

    def __init__(self):

        self.index = None
        self.documents = None

    def build_index(self, embeddings, documents):

        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2 or len(embeddings) == 0:
            raise ValueError("Invalid embeddings.")

        if len(embeddings) != len(documents):
            raise ValueError(
                "Embeddings and documents count must match."
            )

        dimension = embeddings.shape[1]

        # Create FAISS inner product index
        self.index = faiss.IndexFlatIP(dimension)

        # Store embeddings
        self.index.add(embeddings)

        # Store corresponding dataset records
        self.documents = documents.reset_index(drop=True)

        return self.index

    def search(self, query_embedding, top_k=3):

        if self.index is None:
            raise ValueError("Vector index has not been created.")

        query_embedding = np.ascontiguousarray(
            query_embedding,
            dtype=np.float32
        )

        top_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            row = self.documents.iloc[int(idx)]

            results.append({
                "id": int(row["id"]),
                "category": str(row["category"]),
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "document": str(row["document"]),
                "score": float(score)
            })

        return results