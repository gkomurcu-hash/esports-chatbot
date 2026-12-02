import os
from dotenv import load_dotenv
import chromadb
from llama_index.core import VectorStoreIndex, Settings, PromptTemplate
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

load_dotenv()

# 1) Settings: the embedding model must match the one in the build exactly
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")
Settings.llm = Ollama(model="gemma3:4b", request_timeout=300.0)

# 2) Open the saved index: the path and collection name must match build_index.py exactly
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection("esports")
vector_store = ChromaVectorStore(chroma_collection=collection)
index = VectorStoreIndex.from_vector_store(vector_store)

# 3) Bot rules
qa_template = PromptTemplate(
    "Context:\n---------------------\n{context_str}\n---------------------\n"
    "Answer using only this context. If it is not in the context, "
    "write exactly this sentence: 'Nuh uhhh, Prof. Griffin will cut points if I answer this random question.' "
    "Do not guess. Answer in English. "
    "If the question asks how many players a team has, use the number in "
    "parentheses after the team name, for example 'LoL (7)' means 7 players.\n"
    "Question: {query_str}\nAnswer: "
)
query_engine = index.as_query_engine(similarity_top_k=3, text_qa_template=qa_template)

REFUSAL_SENTENCE = "Nuh uhhh, Prof. Griffin will cut points if I answer this random question."  # must match the refusal sentence in the template

# 4) Question-answer loop
while True:
    question = input("\nYour question (q to quit): ")
    if question.lower() == "q":
        break
    answer = query_engine.query(question)
    text = str(answer)
    if REFUSAL_SENTENCE in text:
        text = REFUSAL_SENTENCE
    if "fifa" in question.lower():
        print("\nJP, I know this question would come. You did so well.")
    print("\nAnswer:", text)
    print("\nSources:")
    for node in answer.source_nodes:
        print("-", node.get_content()[:120], "...")
