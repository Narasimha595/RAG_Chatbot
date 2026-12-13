from rag.retriever import Retriever
from config import REFUSAL_MESSAGE


print("Initializing RAG Retriever...")

retriever = Retriever()

print("Retriever initialized successfully!")


while True:

    question = input("\nEnter your question: ").strip()

    if question.lower() in ["exit", "quit"]:
        print("Chatbot closed.")
        break

    if not question:
        print("Please enter a question.")
        continue

    results = retriever.retrieve(question)

    if not results:
        print(REFUSAL_MESSAGE)
        continue

    print("\nRetrieved Records")
    print("=" * 60)

    for result in results:

        print(f"Source ID: {result['id']}")
        print(f"Category: {result['category']}")
        print(f"Question: {result['question']}")
        print(f"Answer: {result['answer']}")
        print(f"Similarity Score: {result['score']:.4f}")

        print("-" * 60)

    print("\nContext for LLM:")
    print(retriever.get_context(results))