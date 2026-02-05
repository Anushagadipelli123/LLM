from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

Settings.llm = Ollama(
    model="gemma3:4b",
    temperature=0,
    request_timeout=300  # ⬅️ increased to 5 minutes
)

Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    request_timeout=300
)

storage_context = StorageContext.from_defaults(
    persist_dir="storage"
)

index = load_index_from_storage(storage_context)
query_engine = index.as_query_engine(similarity_top_k=3)

question = input("Ask your question: ")

try:
    response = query_engine.query(question)
    print("\nAnswer:\n", response.response)
except Exception as e:
    print("\n⚠️ Model timed out. Try again.")
