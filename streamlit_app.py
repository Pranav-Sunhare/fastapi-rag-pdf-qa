import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG PDF Q&A", page_icon="📄", layout="wide")
st.title("📄 RAG PDF Q&A Assistant")
st.caption("Upload a PDF to index it in ChromaDB, then ask questions powered by Groq.")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar: PDF Upload ---
with st.sidebar:
    st.header("1. Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if st.button("Upload & Index", disabled=uploaded_file is None, use_container_width=True):
        with st.spinner("Uploading and indexing PDF..."):
            try:
                files = {
                    "file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")
                }
                response = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=120)

                if response.status_code == 200:
                    data = response.json()
                    st.success(f"✅ {data['filename']} indexed ({data['chunks_added']} chunks added).")
                else:
                    detail = response.json().get("detail", response.text)
                    st.error(f"Upload failed: {detail}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to FastAPI server. Make sure uvicorn is running on port 8000.")
            except Exception as exc:
                st.error(f"Error: {exc}")

    st.divider()
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Area: Chat Interface ---
st.header("2. Ask Questions")

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"Sources: {', '.join(msg['sources'])}")

# Chat input box
if prompt := st.chat_input("Ask something about your uploaded PDF..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call FastAPI /ask endpoint
    with st.chat_message("assistant"):
        with st.spinner("Searching PDF and generating answer..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/ask",
                    json={"query": prompt},
                    timeout=120,
                )

                if response.status_code == 200:
                    data = response.json()
                    answer = data["answer"]
                    sources = data.get("sources", [])

                    st.markdown(answer)
                    if sources:
                        st.caption(f"Sources: {', '.join(sources)}")

                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                else:
                    detail = response.json().get("detail", response.text)
                    st.error(f"Error: {detail}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to FastAPI server. Make sure uvicorn is running on port 8000.")
            except Exception as exc:
                st.error(f"Error: {exc}")