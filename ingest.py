from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# LLM for answering
Settings.llm = Ollama(model="gemma3:4b", temperature=0)

# Embedding model (THIS WAS THE ISSUE)
Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text"
)

# Load PDF documents
documents = SimpleDirectoryReader("data/pdfs").load_data()
print(f"Loaded {len(documents)} documents")

# Create vector index
index = VectorStoreIndex.from_documents(documents)

# Persist index
index.storage_context.persist(persist_dir="storage")

print("✅ Ingestion complete. Vector store saved.")
