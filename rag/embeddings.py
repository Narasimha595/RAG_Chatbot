import numpy as np
from functools import lru_cache
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model():

    model = SentenceTransformer(EMBEDDING_MODEL)

    return model


def create_embeddings(documents):

    model = get_embedding_model()

    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return np.asarray(embeddings, dtype=np.float32)


def embed_query(question):

    model = get_embedding_model()

    embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.asarray(embedding, dtype=np.float32)