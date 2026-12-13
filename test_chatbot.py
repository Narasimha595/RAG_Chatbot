from rag.chatbot import RAGChatbot
import time


print("=" * 60)
print("          COLLEGE RAG CHATBOT")
print("=" * 60)

print("\nInitializing chatbot...")

chatbot = RAGChatbot()

print("\nChatbot initialized successfully!")
print("Type 'exit' to close the chatbot.")


while True:

    question = input("\nYou: ").strip()

    if question.lower() in ["exit", "quit"]:
        print("Chatbot closed successfully.")
        break

    try:

        start_time = time.perf_counter()

        result = chatbot.ask(question)

        end_time = time.perf_counter()

        print("\nChatbot:", result["answer"])

        print(f"\nResponse Time: {end_time - start_time:.2f} seconds")

        print(f"Status: {result['status']}")

        if result["sources"]:

            print(
                f"Top Similarity Score: "
                f"{result['confidence']:.4f}"
            )

            print("\nRetrieved Sources:")
            print("-" * 60)

            for source in result["sources"]:

                print(f"Source ID: {source['id']}")
                print(f"Category: {source['category']}")
                print(f"Question: {source['question']}")
                print(f"Answer: {source['answer']}")
                print(f"Similarity: {source['score']:.4f}")

                print("-" * 60)

    except Exception as error:

        print("\nError:", str(error))