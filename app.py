import streamlit as st
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="MAHA Knowledge Assistant",
    page_icon="🕉️",
    layout="centered",
)

# -------------------------------
# Header with Icon
# -------------------------------
col1, col2 = st.columns([1, 6])

with col1:
    try:
        st.image("mruthyunjaya.png", width=80)
    except Exception:
        st.write("🕉️")

with col2:
    st.markdown(
        """
        ## MAHA Knowledge Assistant  
        _Blood Cancer – Educational AI Assistant_
        """
    )

# -------------------------------
# Medical Disclaimer
# -------------------------------
st.warning(
    "⚠️ **Medical Disclaimer**\n\n"
    "This assistant is for educational purposes only.\n\n"
    "**It is NOT a substitute for professional medical advice.**"
)

# -------------------------------
# LLM & Embeddings Configuration
# -------------------------------
Settings.llm = Ollama(
    model="gemma3:4b",
    temperature=0,
    request_timeout=120
)

Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    request_timeout=120
)

# -------------------------------
# Load Vector Index
# -------------------------------
@st.cache_resource(show_spinner=False)
def load_index():
    storage_context = StorageContext.from_defaults(
        persist_dir="storage"
    )
    return load_index_from_storage(storage_context)

index = load_index()

query_engine = index.as_query_engine(
    similarity_top_k=3
)

# -------------------------------
# Initialize Chat History
# -------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------------
# User Input
# -------------------------------
question = st.text_input(
    "Ask a question about blood cancer:",
    placeholder="What is leukemia?"
)

# -------------------------------
# Process Question (CRASH SAFE)
# -------------------------------
if question:
    with st.spinner("Thinking..."):
        try:
            response = query_engine.query(question)

            st.session_state.chat_history.append(
                ("user", question)
            )
            st.session_state.chat_history.append(
                ("assistant", response.response)
            )

        except Exception:
            st.error("⏳ The model took too long to respond.")
            st.info(
                "This is normal for local LLMs.\n\n"
                "Please wait a moment and try again."
            )

# -------------------------------
# Display Chat History
# -------------------------------
for role, message in st.session_state.chat_history:
    if role == "user":
        st.markdown(f"**🧑 You:** {message}")
    else:
        st.markdown(f"**🤖 Assistant:** {message}")
