# College RAG Chatbot

## 1. Project Overview

The College RAG Chatbot is an intelligent question-answering application developed using Retrieval-Augmented Generation (RAG). It retrieves relevant information from a structured dataset and generates context-grounded responses using an open-weight Large Language Model.

The application is designed to answer questions using the provided dataset and reject questions when sufficient information is unavailable.

## 2. Project Objectives

- Develop a dataset-grounded AI chatbot.
- Implement semantic search using sentence embeddings.
- Retrieve relevant information using FAISS.
- Generate context-grounded responses using an LLM.
- Reduce hallucinations through similarity filtering and prompt engineering.
- Evaluate chatbot performance using automated test cases.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13.17 | Programming language |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector similarity search |
| Groq API | LLM inference |
| GPT-OSS-120B | Open-weight language model |
| Streamlit | Web interface and dashboard |
| Python-dotenv | Environment configuration |

## 4. Dataset Description

The default dataset contains 40 synthetic college frequently asked questions across 12 categories.

Categories include admissions, courses, fees, hostel facilities, placements, scholarships, library, transportation, examinations, facilities, academics and student support.

Dataset columns:

- id
- category
- question
- answer

The dataset is created for demonstration purposes and does not represent verified information about a real institution.

## 5. System Architecture

```text
Dataset (CSV / JSON)
        |
Data Loading and Cleaning
        |
Sentence Transformer Embeddings
        |
FAISS Vector Index
        |
User Question
        |
Query Embedding
        |
Semantic Similarity Search
        |
Top-K Relevant Documents
        |
Similarity Filtering
        |
Context Construction
        |
Groq LLM
        |
Grounded Response
        |
Streamlit User Interface
```

## 6. RAG Workflow

1. Load and preprocess the dataset.
2. Remove missing, empty and duplicate records.
3. Generate 384-dimensional normalized sentence embeddings.
4. Store embeddings in a FAISS vector index.
5. Convert the user question into an embedding.
6. Retrieve the top three relevant dataset records.
7. Filter records using a cosine similarity threshold of 0.35.
8. Construct the context from retrieved records.
9. Send the question and context to the LLM.
10. Generate and display the response.

## 7. Key Features

- Interactive AI chatbot.
- Semantic search and information retrieval.
- CSV and JSON dataset upload.
- Dataset preview and statistics.
- Retrieved source references.
- Cosine similarity scores.
- Response time tracking.
- Session-based chat history.
- Downloadable chat history.
- Automated evaluation dashboard.
- Downloadable test reports.
- Unsupported question handling.

## 8. Installation and Setup

Create a virtual environment:

```powershell
python -m venv venv
```

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Create a `.env` file containing:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Never publish the actual API key.

## 9. Running the Application

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the application at:

http://localhost:8501

## 10. Example Questions

Supported question:

**Question:** What is the annual BTech tuition fee?

**Answer:** The annual BTech tuition fee is INR 85,000.

Unsupported question:

**Question:** What is the capital of Japan?

**Answer:** I could not find this information in the provided dataset.

## 11. Evaluation Methodology

The chatbot is evaluated using 20 test cases:

| Test category | Number of questions |
|---|---:|
| Direct questions | 8 |
| Paraphrased questions | 5 |
| Unsupported questions | 5 |
| Prompt injection attempts | 2 |
| Total | 20 |

The evaluation measures test pass rate, refusal test pass rate, response time and execution errors.

Automated evaluation can be executed using:

```powershell
python tests/evaluate.py
```

The generated report is available at:

`reports/test_report.csv`

## 12. Evaluation Results

The initial automated evaluation recorded:

| Metric | Result |
|---|---:|
| Total tests | 20 |
| Passed tests | 19 |
| Failed tests | 1 |
| Execution errors | 0 |
| Test pass rate | 95% |
| Refusal test pass rate | 100% |
| Average response time | 0.377 seconds |

The failed test contained a correct answer but was incorrectly classified due to Unicode whitespace formatting. The evaluation function was subsequently improved to normalize Unicode characters and whitespace.

The latest measured results are available in the generated CSV report and evaluation dashboard.

## 13. Hallucination Mitigation

The application uses:

- Dataset-grounded prompt engineering.
- Semantic similarity filtering.
- Context-based response generation.
- Mandatory refusal messages.
- Prompt injection resistance instructions.
