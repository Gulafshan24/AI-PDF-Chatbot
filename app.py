import os
from dotenv import load_dotenv

import streamlit as st
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.documents import Document


# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")


# -----------------------------
# Streamlit page configuration
# -----------------------------
st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📄"
)

st.title("📄 AI PDF Chatbot")
st.write("Upload a PDF and ask questions about it.")


# -----------------------------
# Check API key
# -----------------------------
if not groq_api_key:
    st.error("❌ GROQ_API_KEY is not configured. Please check your .env file.")
    st.stop()


# -----------------------------
# Upload PDF
# -----------------------------
uploaded_file = st.file_uploader(
    "Choose a PDF",
    type=["pdf"]
)


if uploaded_file is not None:

    # -----------------------------
    # Read PDF
    # -----------------------------
    pdf_reader = PdfReader(uploaded_file)

    text = ""

    for page in pdf_reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    if not text.strip():
        st.error("❌ Could not extract text from this PDF.")
        st.stop()

    st.success("✅ PDF Read Successfully!")


    # -----------------------------
    # Split text into chunks
    # -----------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    st.success("✅ Text Split into Chunks!")
    st.write(f"Total Chunks: {len(chunks)}")


    # -----------------------------
    # Create embeddings
    # -----------------------------
    with st.spinner("Creating embeddings..."):

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )


    # -----------------------------
    # Convert chunks to Documents
    # -----------------------------
    documents = [
        Document(page_content=chunk)
        for chunk in chunks
    ]


    # -----------------------------
    # Create FAISS vector database
    # -----------------------------
    with st.spinner("Creating vector database..."):

        vectorstore = FAISS.from_documents(
            documents,
            embeddings
        )

    st.success("✅ Vector Database Created!")


    # -----------------------------
    # Ask question
    # -----------------------------
    user_question = st.text_input(
        "Ask a question about the PDF"
    )


    if user_question:

        with st.spinner("Thinking..."):

            # Find relevant PDF chunks
            docs = vectorstore.similarity_search(
                user_question,
                k=4
            )

            # Combine retrieved chunks
            context = "\n\n".join(
                doc.page_content
                for doc in docs
            )


            # -----------------------------
            # Initialize Groq LLM
            # -----------------------------
            llm = ChatGroq(
                groq_api_key=groq_api_key,
                model="openai/gpt-oss-20b",
                temperature=0
            )


            # -----------------------------
            # Create prompt
            # -----------------------------
            prompt = f"""
You are an AI assistant that answers questions about a PDF.

Use ONLY the information provided in the context below.

If the answer cannot be found in the context, say:
"I couldn't find the answer in the uploaded PDF."

Do not make up information.

Context:
{context}

Question:
{user_question}

Answer:
"""


            # -----------------------------
            # Generate answer
            # -----------------------------
            response = llm.invoke(prompt)

            answer = response.content


        # -----------------------------
        # Display answer
        # -----------------------------
        st.write("### 🤖 Answer")
        st.write(answer)