
import requests
import streamlit as st


# ----------------------------------
# Configuration
# ----------------------------------

API_URL = "http://127.0.0.1:8000"

HEALTH_URL = f"{API_URL}/health"
UPLOAD_URL = f"{API_URL}/upload"
CHAT_URL = f"{API_URL}/chat"

ALLOWED_EXTENSIONS = ["pdf", "docx", "txt"]


# ----------------------------------
# Page configuration
# ----------------------------------

st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ----------------------------------
# Custom styling
# ----------------------------------

st.markdown("""
<style>

.main-title {
    font-size: 34px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    color: gray;
    font-size: 15px;
    margin-bottom: 25px;
}

.stChatMessage {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ----------------------------------
# Session state
# ----------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "upload_result" not in st.session_state:
    st.session_state.upload_result = None


# ----------------------------------
# Backend health check
# ----------------------------------

def check_api_health():

    try:

        response = requests.get(
            HEALTH_URL,
            timeout=5
        )

        response.raise_for_status()

        return True, response.json()

    except requests.RequestException as error:

        return False, str(error)


# ----------------------------------
# Document upload
# ----------------------------------

def upload_documents(uploaded_files):

    files = []

    for uploaded_file in uploaded_files:

        file_content = uploaded_file.getvalue()

        files.append(
            (
                "files",
                (
                    uploaded_file.name,
                    file_content,
                    uploaded_file.type or "application/octet-stream"
                )
            )
        )

    response = requests.post(
        UPLOAD_URL,
        files=files,
        timeout=300
    )

    response.raise_for_status()

    return response.json()


# ----------------------------------
# Ask RAG assistant
# ----------------------------------

def ask_question(question):

    response = requests.post(
        CHAT_URL,
        json={
            "question": question
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()


# ----------------------------------
# Display sources
# ----------------------------------

def display_sources(sources):

    if not sources:

        st.caption("No source documents were returned.")

        return

    with st.expander("📚 View source documents"):

        for index, source in enumerate(sources, start=1):

            if isinstance(source, dict):

                source_name = source.get(
                    "source",
                    source.get("filename", "Unknown source")
                )

                page = source.get("page")

                score = source.get("score")

                text = source.get("text", "")

                st.markdown(
                    f"**Source {index}: {source_name}**"
                )

                if page is not None:

                    st.caption(f"Page: {page}")

                if score is not None:

                    try:

                        st.caption(
                            f"Similarity score: {float(score):.4f}"
                        )

                    except (TypeError, ValueError):

                        st.caption(f"Similarity score: {score}")

                if text:

                    st.write(text)

            else:

                st.write(source)

            if index < len(sources):

                st.divider()


# ==================================
# SIDEBAR
# ==================================

with st.sidebar:

    st.title("🤖 Enterprise RAG")

    st.caption("Document Intelligence Assistant")

    st.divider()

    # Backend status

    st.subheader("System Status")

    api_healthy, health_info = check_api_health()

    if api_healthy:

        st.success("Backend Connected")

        st.caption(
            health_info.get(
                "application",
                "API is running"
            )
        )

    else:

        st.error("Backend Disconnected")

        st.caption(
            "Start the FastAPI server to use the assistant."
        )

    st.divider()

    # Document upload

    st.subheader("📁 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose company documents",
        type=ALLOWED_EXTENSIONS,
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX and TXT."
    )

    if uploaded_files:

        st.caption(
            f"{len(uploaded_files)} document(s) selected."
        )

        for file in uploaded_files:

            st.write(f"📄 {file.name}")

        upload_button = st.button(
            "Upload and Index",
            use_container_width=True,
            disabled=not api_healthy
        )

        if upload_button:

            with st.spinner(
                "Uploading and indexing documents..."
            ):

                try:

                    result = upload_documents(uploaded_files)

                    st.session_state.upload_result = result

                    st.success("Upload request completed!")

                except requests.RequestException as error:

                    st.error(
                        f"Upload failed: {error}"
                    )

                except Exception as error:

                    st.error(
                        f"Unexpected error: {error}"
                    )

    # Upload result

    if st.session_state.upload_result:

        result = st.session_state.upload_result

        st.divider()

        st.subheader("Indexing Result")

        st.write(
            f"Uploaded: {result.get('uploaded_count', 0)}"
        )

        st.write(
            f"Failed: {result.get('failed_count', 0)}"
        )

        indexing = result.get("indexing", {})

        if indexing.get("status") == "completed":

            st.success("Indexing completed")

            indexing_details = indexing.get("result") or {}

            if indexing_details:

                st.write(
                    f"New documents: "
                    f"{indexing_details.get('new_documents', 0)}"
                )

                st.write(
                    f"New chunks: "
                    f"{indexing_details.get('new_chunks', 0)}"
                )

                st.write(
                    f"Total vectors: "
                    f"{indexing_details.get('total_vectors', 0)}"
                )

        elif indexing.get("status") == "failed":

            st.error("Indexing failed")

            st.caption(indexing.get("error"))

        for item in result.get("failed_files", []):

            st.warning(
                f"{item.get('filename')}: {item.get('error')}"
            )

    st.divider()

    # Clear conversation

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ==================================
# MAIN CHAT INTERFACE
# ==================================

st.markdown(
    '<div class="main-title">Enterprise AI Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Ask questions and get answers from your company documents.'
    '</div>',
    unsafe_allow_html=True
)


# ----------------------------------
# Welcome screen
# ----------------------------------

if not st.session_state.messages:

    st.info(
        "Welcome! Upload your company documents using the sidebar "
        "and start asking questions."
    )

    st.markdown("### Example questions")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            "- What is the company approval process?\n"
            "- Summarize the uploaded documents."
        )

    with col2:

        st.markdown(
            "- What are the important company policies?\n"
            "- Which department approves a workflow?"
        )


# ----------------------------------
# Display chat history
# ----------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_sources(
                message.get("sources", [])
            )


# ----------------------------------
# Chat input
# ----------------------------------

question = st.chat_input(
    "Ask something about your company documents..."
)


if question:

    if not api_healthy:

        st.error(
            "Backend is not connected. Start the FastAPI server first."
        )

    else:

        # Display user message

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        # Generate assistant response

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    result = ask_question(question)

                    answer = result.get(
                        "answer",
                        "No answer was returned."
                    )

                    sources = result.get("sources", [])

                    status = result.get("status", "unknown")

                    st.markdown(answer)

                    display_sources(sources)

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": answer,

                        "sources": sources,

                        "status": status

                    })

                except requests.RequestException as error:

                    error_message = (
                        f"Unable to get an answer from the API: {error}"
                    )

                    st.error(error_message)

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": error_message,

                        "sources": []

                    })

                except Exception as error:

                    error_message = f"Unexpected error: {error}"

                    st.error(error_message)

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": error_message,

                        "sources": []

                    })
