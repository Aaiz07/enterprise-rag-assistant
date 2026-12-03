
import streamlit as st
import fitz
import faiss
import numpy as np
from docx import Document
from io import BytesIO
from sentence_transformers import SentenceTransformer
from google import genai


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Enterprise RAG-Based AI Assistant")
st.caption("Upload company documents and ask questions using AI.")


# --------------------------------------------------
# GEMINI API CONFIGURATION
# --------------------------------------------------

try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
except Exception:
    st.error(
        "Gemini API key not found. "
        "Please configure GEMINI_API_KEY in Streamlit Cloud Secrets."
    )
    st.stop()


# --------------------------------------------------
# LOAD EMBEDDING MODEL
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


with st.spinner("Loading embedding model..."):
    embedding_model = load_embedding_model()


# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------

if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()


# --------------------------------------------------
# DOCUMENT TEXT EXTRACTION
# --------------------------------------------------

def extract_document_text(uploaded_file):

    filename = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    extracted_pages = []

    if filename.endswith(".pdf"):

        pdf_document = fitz.open(
            stream=file_bytes,
            filetype="pdf"
        )

        for page_number, page in enumerate(pdf_document, start=1):

            text = page.get_text("text")

            if text.strip():
                extracted_pages.append({
                    "text": text,
                    "page": page_number
                })

        pdf_document.close()

    elif filename.endswith(".docx"):

        document = Document(BytesIO(file_bytes))

        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        )

        if text.strip():
            extracted_pages.append({
                "text": text,
                "page": "N/A"
            })

    elif filename.endswith(".txt"):

        text = file_bytes.decode("utf-8", errors="ignore")

        if text.strip():
            extracted_pages.append({
                "text": text,
                "page": "N/A"
            })

    else:
        raise ValueError("Unsupported file format.")

    return extracted_pages


# --------------------------------------------------
# TEXT CHUNKING
# --------------------------------------------------

def create_chunks(text, chunk_size=500, overlap=100):

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk_text = " ".join(words[start:end])

        if chunk_text.strip():
            chunks.append(chunk_text)

        start += chunk_size - overlap

    return chunks


# --------------------------------------------------
# DOCUMENT INDEXING
# --------------------------------------------------

def index_uploaded_document(uploaded_file):

    filename = uploaded_file.name

    pages = extract_document_text(uploaded_file)

    if not pages:
        raise ValueError("No readable text found in this document.")

    new_chunks = []

    for page_data in pages:

        page_chunks = create_chunks(page_data["text"])

        for chunk in page_chunks:

            new_chunks.append({
                "text": chunk,
                "source": filename,
                "page": page_data["page"]
            })

    if not new_chunks:
        raise ValueError("No text chunks could be generated.")

    texts = [item["text"] for item in new_chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    dimension = embeddings.shape[1]

    if st.session_state.faiss_index is None:

        st.session_state.faiss_index = faiss.IndexFlatIP(dimension)

    st.session_state.faiss_index.add(embeddings)

    st.session_state.chunks.extend(new_chunks)

    st.session_state.processed_files.add(filename)

    return len(new_chunks)


# --------------------------------------------------
# DOCUMENT UPLOAD SECTION
# --------------------------------------------------

st.subheader("📄 Upload Documents")

uploaded_files = st.file_uploader(
    "Upload PDF, DOCX or TXT files",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)

if st.button("Process and Index Documents", type="primary"):

    if not uploaded_files:
        st.warning("Please upload at least one document.")

    else:

        for uploaded_file in uploaded_files:

            if uploaded_file.name in st.session_state.processed_files:
                st.info(f"{uploaded_file.name} is already indexed.")
                continue

            try:

                with st.spinner(f"Processing {uploaded_file.name}..."):

                    chunk_count = index_uploaded_document(uploaded_file)

                st.success(
                    f"{uploaded_file.name}: "
                    f"{chunk_count} chunks indexed successfully."
                )

            except Exception as error:

                st.error(
                    f"Error processing {uploaded_file.name}: {error}"
                )


# --------------------------------------------------
# DOCUMENT STATUS
# --------------------------------------------------

st.divider()

st.subheader("📚 Indexed Documents")

if st.session_state.processed_files:

    for filename in sorted(st.session_state.processed_files):
        st.write(f"✅ {filename}")

    st.write(
        f"**Total indexed chunks:** {len(st.session_state.chunks)}"
    )

else:
    st.info("No documents indexed yet.")


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

def retrieve_context(question, top_k=3):

    if st.session_state.faiss_index is None:
        return []

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    k = min(top_k, st.session_state.faiss_index.ntotal)

    scores, indices = st.session_state.faiss_index.search(
        query_embedding,
        k
    )

    results = []

    for score, index_position in zip(scores[0], indices[0]):

        if index_position < 0:
            continue

        chunk = st.session_state.chunks[index_position]

        results.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "page": chunk["page"],
            "similarity": float(score)
        })

    return results


# --------------------------------------------------
# GEMINI ANSWER GENERATION
# --------------------------------------------------

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return "I could not find relevant information in the indexed documents."

    context = "\n\n".join(
        f"Source: {item['source']}, Page: {item['page']}\n"
        f"{item['text']}"
        for item in retrieved_chunks
    )

    prompt = f"""
You are an enterprise AI assistant.

Answer the user's question using only the provided document context.

Rules:
1. Do not invent facts.
2. If the answer is not available in the context, clearly say so.
3. Give a clear and professional answer.
4. Use the document context as your primary source.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text or "No answer was generated."


# --------------------------------------------------
# CHAT SECTION
# --------------------------------------------------

st.divider()

st.subheader("💬 Ask Questions")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask something about your uploaded documents...")

if question:

    if st.session_state.faiss_index is None:

        st.warning("Please upload and index documents first.")

    else:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching documents and generating answer..."):

                try:

                    retrieved_chunks = retrieve_context(question)

                    answer = generate_answer(
                        question,
                        retrieved_chunks
                    )

                    st.markdown(answer)

                    st.markdown("### 📌 Sources")

                    for item in retrieved_chunks:

                        st.write(
                            f"**File:** {item['source']} | "
                            f"**Page:** {item['page']} | "
                            f"**Similarity:** {item['similarity']:.3f}"
                        )

                        with st.expander("View retrieved content"):
                            st.write(item["text"])

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:

                    st.error(f"An error occurred: {error}")


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("System Information")

    st.write("**Frontend:** Streamlit")

    st.write("**LLM:** Gemini 2.5 Flash")

    st.write("**Embeddings:** all-MiniLM-L6-v2")

    st.write("**Vector Database:** FAISS")

    st.write("**Retrieval:** Semantic Search")

    if st.button("Clear Indexed Documents and Chat"):

        st.session_state.faiss_index = None
        st.session_state.chunks = []
        st.session_state.processed_files = set()
        st.session_state.chat_history = []

        st.rerun()
