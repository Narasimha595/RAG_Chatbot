import sys
import time
import re
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

from rag.chatbot import RAGChatbot
from config import REFUSAL_MESSAGE

TEST_FILE = BASE_DIR / "tests" / "test_questions.csv"
REPORT_FILE = BASE_DIR / "reports" / "test_report.csv"

def normalize(text):

    import unicodedata

    text = unicodedata.normalize("NFKC", str(text))

    text = text.lower().replace(",", "")

    text = re.sub(r"\s+", " ", text)

    text = re.sub(
        r"(\d)\s*(am|pm)\b",
        r"\1 \2",
        text
    )

    return text.strip()


def check_answer(answer, expected):

    if expected == "REFUSAL":
        return answer.strip() == REFUSAL_MESSAGE

    if answer.strip() == REFUSAL_MESSAGE:
        return False

    answer = normalize(answer)

    groups = expected.split(";")

    return all(
        any(
            re.search(
                r"\b" + re.escape(normalize(keyword)) + r"\b",
                answer
            )
            for keyword in group.split("|")
        )
        for group in groups
    )

    return all(
        any(
            re.search(
                r"\b" + re.escape(normalize(keyword)) + r"\b",
                answer
            )
            for keyword in group.split("|")
        )
        for group in groups
    )

def run_evaluation(progress_callback=None):

    chatbot = RAGChatbot()

    test_df = pd.read_csv(TEST_FILE)

    records = []

    for index, row in test_df.iterrows():

        start = time.perf_counter()

        try:

            result = chatbot.ask(row["question"])

            answer = result["answer"]

            passed = check_answer(
                answer,
                str(row["expected_keywords"])
            )

            status = "PASS" if passed else "FAIL"

            similarity = result["confidence"]

        except Exception as error:

            answer = str(error)

            status = "ERROR"

            similarity = 0.0

        response_time = round(
            time.perf_counter() - start,
            3
        )

        records.append({
            "ID": row["id"],
            "Question": row["question"],
            "Type": row["type"],
            "Expected": row["expected_keywords"],
            "Generated Answer": answer,
            "Status": status,
            "Similarity": round(similarity, 4),
            "Response Time": response_time
        })

        if progress_callback:

            progress_callback(
                (index + 1) / len(test_df)
            )

        print(
            f"Test {index + 1}/{len(test_df)}: {status}"
        )

    report = pd.DataFrame(records)

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(REPORT_FILE, index=False)

    return report

if __name__ == "__main__":

    report = run_evaluation()

    total = len(report)

    passed = (report["Status"] == "PASS").sum()

    print("\nEVALUATION RESULTS")
    print("=" * 50)

    print("Total Tests:", total)
    print("Passed:", passed)
    print("Failed:", (report["Status"] == "FAIL").sum())
    print("Errors:", (report["Status"] == "ERROR").sum())

    print(f"Pass Rate: {passed / total * 100:.2f}%")

    print(
        f"Average Response Time: "
        f"{report['Response Time'].mean():.3f} seconds"
    )

    print("Report saved:", REPORT_FILE)