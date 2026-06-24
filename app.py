import os
import streamlit as st
from rag_core import create_vector_store_from_pdf, ask_pdf

UPLOAD_FOLDER = "uploaded_pdfs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

st.set_page_config(
    page_title="PDF Chatbot with Ollama",
    page_icon="📘",
    layout="wide"
)

st.title("📘 PDF Chatbot using Local Ollama + Qdrant")
st.markdown("Upload a PDF, index it, and ask questions from it.")

# session state
if "pdf_ready" not in st.session_state:
    st.session_state.pdf_ready = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("⚙️ Controls")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded_file is not None:
        pdf_path = os.path.join(UPLOAD_FOLDER, uploaded_file.name)

        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.read())

        if st.button("Process PDF"):
            with st.spinner("Reading PDF, creating chunks, and storing embeddings..."):
                try:
                    vector_store, total_pages, total_chunks = create_vector_store_from_pdf(pdf_path)

                    st.session_state.pdf_ready = True
                    st.session_state.pdf_name = uploaded_file.name
                    st.session_state.chat_history = []

                    st.success("PDF processed successfully!")
                    st.info(f"Pages loaded: {total_pages}")
                    st.info(f"Chunks created: {total_chunks}")

                except Exception as e:
                    st.error(f"Error while processing PDF: {str(e)}")

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.success("Chat cleared.")

    if st.session_state.pdf_name:
        st.markdown(f"**Current PDF:** `{st.session_state.pdf_name}`")


# ---------------- MAIN AREA ----------------
if not st.session_state.pdf_ready:
    st.warning("Please upload and process a PDF first.")
else:
    st.subheader("💬 Ask questions from your PDF")

    user_question = st.text_input("Enter your question")

    if st.button("Ask") and user_question.strip():
        with st.spinner("Searching PDF and generating answer..."):
            try:
                answer, docs = ask_pdf(user_question)

                st.session_state.chat_history.append({
                    "question": user_question,
                    "answer": answer
                })

            except Exception as e:
                st.error(f"Error: {str(e)}")

    # display chat history
    if st.session_state.chat_history:
        st.markdown("---")
        st.subheader("Conversation")

        for i, chat in enumerate(st.session_state.chat_history, start=1):
            st.markdown(f"### Q{i}: {chat['question']}")
            st.write(chat["answer"])
            st.markdown("---")