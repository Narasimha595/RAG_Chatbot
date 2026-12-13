import streamlit as st
import pandas as pd
import time
import tempfile
import hashlib
from pathlib import Path

from rag.chatbot import RAGChatbot
from config import DATASET_PATH, GROQ_MODEL, EMBEDDING_MODEL


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="College RAG Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f8fafc;
}

[data-testid="stSidebar"] {
    background-color: #eaf0f8;
}

[data-testid="stSidebar"] * {
    color: #1e293b;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #1e3a8a;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 17px;
    color: #64748b;
    margin-bottom: 25px;
}

[data-testid="stChatMessage"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 10px;
}

[data-testid="stChatMessage"] p {
    color: #1e293b;
}

[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stMetric"] * {
    color: #1e293b;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "dataset_id" not in st.session_state:
    st.session_state.dataset_id = None

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# --------------------------------------------------
# CACHE RAG CHATBOT
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def initialize_chatbot(file_path, dataset_id):
    return RAGChatbot(file_path)


@st.cache_resource(show_spinner=False)
def initialize_uploaded_chatbot(file_bytes, suffix):

    with tempfile.TemporaryDirectory() as folder:

        file_path = Path(folder) / f"dataset{suffix}"
        file_path.write_bytes(file_bytes)

        chatbot = RAGChatbot(file_path)

    return chatbot


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🎓 College AI")

    st.caption("Dataset-Grounded RAG Assistant")

    st.divider()

    st.subheader("📂 Dataset Configuration")

    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv", "json"],
        help="Dataset must contain question and answer columns."
    )

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()

        dataset_id = hashlib.sha256(
            file_bytes
        ).hexdigest()

        dataset_name = uploaded_file.name

    else:

        dataset_id = hashlib.sha256(
            DATASET_PATH.read_bytes()
        ).hexdigest()

        dataset_name = "college_faq.csv"

    if st.session_state.dataset_id != dataset_id:

        st.session_state.messages = []
        st.session_state.pending_question = None
        st.session_state.dataset_id = dataset_id

    st.success(f"Active Dataset: {dataset_name}")

    st.divider()

    st.subheader("⚙️ Model Configuration")

    st.write("**LLM:**", GROQ_MODEL)

    st.write("**Embedding Model:**", EMBEDDING_MODEL)

    st.write("**Vector Database:** FAISS")

    st.write("**Framework:** Streamlit")

    st.divider()

    st.subheader("💡 Sample Questions")

    sample_questions = [
        "What is the annual BTech tuition fee?",
        "What is the annual hostel fee?",
        "What is the highest placement package?",
        "What are the library timings?",
        "What is the minimum attendance requirement?"
    ]

    if uploaded_file is None:

        for sample in sample_questions:

            if st.button(
                sample,
                use_container_width=True
            ):

                st.session_state.pending_question = sample

    else:

        st.caption(
            "Ask questions related to your uploaded dataset."
        )

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.pending_question = None

        st.rerun()

    chat_text = "\n\n".join(
        f"{message['role'].upper()}: {message['content']}"
        for message in st.session_state.messages
    )

    st.download_button(
        label="⬇️ Download Chat History",
        data=chat_text,
        file_name="chat_history.txt",
        mime="text/plain",
        use_container_width=True,
        disabled=not st.session_state.messages
    )

    st.divider()

    st.caption("Powered by Python, FAISS and Groq")


# --------------------------------------------------
# INITIALIZE CHATBOT
# --------------------------------------------------

try:

    with st.spinner("Initializing RAG knowledge base..."):

        if uploaded_file is not None:

            chatbot = initialize_uploaded_chatbot(
                file_bytes,
                Path(dataset_name).suffix.lower()
            )

        else:

            chatbot = initialize_chatbot(
                str(DATASET_PATH),
                dataset_id
            )

except Exception as error:

    st.error("Unable to initialize the chatbot.")

    st.warning(
        "Check your dataset format, API configuration "
        "and internet connection."
    )

    st.stop()


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🎓 College RAG Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent dataset-grounded question answering system'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# DATASET STATISTICS
# --------------------------------------------------

df = chatbot.retriever.df

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Dataset Records",
        len(df)
    )

with col2:

    st.metric(
        "Categories",
        df["category"].nunique()
    )

with col3:

    st.metric(
        "Embedding Dimensions",
        chatbot.retriever.vector_store.index.d
    )

with col4:

    st.metric(
        "Questions Asked",
        sum(
            message["role"] == "user"
            for message in st.session_state.messages
        )
    )

st.divider()


# --------------------------------------------------
# DATASET PREVIEW
# --------------------------------------------------

with st.expander("📊 View Active Dataset"):

    st.dataframe(
        df[["id", "category", "question", "answer"]],
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# SOURCE DISPLAY FUNCTION
# --------------------------------------------------

def display_sources(message):

    sources = message.get("sources", [])

    if sources:

        with st.expander("📚 Retrieved Sources"):

            for source in sources:

                st.markdown(
                    f"**Source ID:** {source['id']}"
                )

                st.write(
                    "**Category:**",
                    source["category"]
                )

                st.write(
                    "**Question:**",
                    source["question"]
                )

                st.write(
                    "**Dataset Answer:**",
                    source["answer"]
                )

                st.write(
                    "**Cosine Similarity:**",
                    f"{source['score']:.4f}"
                )

                st.progress(
                    max(0.0, min(1.0, source["score"]))
                )

                st.divider()

            st.caption(
                "Retrieved records are candidate evidence. "
                "Similarity is not answer accuracy."
            )

    if "response_time" in message:

        st.caption(
            f"⚡ Response Time: "
            f"{message['response_time']:.2f} seconds"
        )


# --------------------------------------------------
# WELCOME MESSAGE
# --------------------------------------------------

if not st.session_state.messages:

    with st.chat_message("assistant", avatar="🎓"):

        st.markdown("""
Hello! I am your **Dataset-Grounded AI Assistant**.

You can ask me questions about the active dataset.

For the default college FAQ dataset, you can ask about
admissions, courses, fees, hostels, placements,
scholarships and campus facilities.

I will answer using the provided dataset and refuse
questions when the required information is unavailable.

**Note:** The default college dataset contains synthetic
sample information for demonstration purposes.
""")


# --------------------------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    avatar = "👤" if message["role"] == "user" else "🎓"

    with st.chat_message(
        message["role"],
        avatar=avatar
    ):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_sources(message)


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about the dataset..."
)

if st.session_state.pending_question:

    question = st.session_state.pending_question

    st.session_state.pending_question = None


# --------------------------------------------------
# PROCESS USER QUESTION
# --------------------------------------------------

if question and question.strip():

    question = question.strip()

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user", avatar="👤"):

        st.markdown(question)

    with st.chat_message("assistant", avatar="🎓"):

        try:

            with st.spinner("Searching dataset and generating answer..."):

                start_time = time.perf_counter()

                result = chatbot.ask(question)

                response_time = (
                    time.perf_counter() - start_time
                )

            message = {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "response_time": response_time,
                "status": result["status"]
            }

        except Exception:

            message = {
                "role": "assistant",
                "content": (
                    "Unable to process the request. "
                    "Please check your API configuration "
                    "or try again later."
                ),
                "sources": [],
                "status": "error"
            }

        st.session_state.messages.append(message)

    st.rerun()