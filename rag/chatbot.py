from config import DATASET_PATH, REFUSAL_MESSAGE
from rag.retriever import Retriever
from rag.generator import AnswerGenerator


class RAGChatbot:

    def __init__(self, file_path=DATASET_PATH):

        self.retriever = Retriever(file_path)
        self.generator = AnswerGenerator()

    def ask(self, question):

        question = question.strip()

        if not question:
            return {
                "answer": "Please enter a valid question.",
                "sources": [],
                "confidence": 0.0,
                "status": "invalid"
            }

        results = self.retriever.retrieve(question)

        if not results:
            return {
                "answer": REFUSAL_MESSAGE,
                "sources": [],
                "confidence": 0.0,
                "status": "not_found"
            }

        context = self.retriever.get_context(results)

        answer = self.generator.generate_answer(
            question,
            context
        )

        if answer == REFUSAL_MESSAGE:
            return {
                "answer": REFUSAL_MESSAGE,
                "sources": [],
                "confidence": 0.0,
                "status": "not_found"
            }

        return {
            "answer": answer,
            "sources": results,
            "confidence": results[0]["score"],
            "status": "success"
        }