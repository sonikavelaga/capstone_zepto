import os
import json
from typing import TypedDict, Literal
import chromadb
from sentence_transformers import SentenceTransformer
from langgraph.graph import StateGraph, START, END
from fastapi import FastAPI
from pydantic import BaseModel, Field
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "zepto_policies"
KEYWORDS = ["delivery", "return", "refund", "membership", "tracking", "cancel", "gift card", "support hours"]

PROMPT_TEMPLATE = """Role: You are a Zepto policy support assistant.

Context:
{context}

Task:
Answer the user's question using only the provided Zepto policy context.

Format:
Return a concise answer grounded in the context. Do not answer using information not present in the provided context.

Length:
Keep the answer brief and directly relevant to the question.

Few-shot example:
User: What is the standard delivery fee for orders below INR 149?
Assistant: Orders below INR 149 incur a flat INR 25 delivery fee.

Negative constraint:
Do not use outside knowledge, assumptions, or information not present in the provided context.

User question:
{question}
"""

class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]
    confidence: float = Field(ge=0, le=1)

class AskRequest(BaseModel):
    query: str

class GraphState(TypedDict, total=False):
    query: str
    intent: Literal["policy_question", "general_question"]
    answer: str
    sources: list[str]
    confidence: float

class PolicyStore:
    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
        self.index_documents()

    def index_documents(self):
        files = sorted([os.path.join(DOCS_DIR, x) for x in os.listdir(DOCS_DIR) if x.endswith(".txt")])
        if len(files) != 8:
            raise RuntimeError("Exactly 8 corpus documents are required.")
        if self.collection.count() >= 8:
            return
        ids, documents, metadatas = [], [], []
        for path in files:
            doc_id = os.path.splitext(os.path.basename(path))[0]
            text = open(path, encoding="utf-8").read().strip()
            ids.append(doc_id)
            documents.append(text)
            metadatas.append({"document_id": doc_id, "chunk_id": doc_id})
        embeddings = self.model.encode(documents, normalize_embeddings=True).tolist()
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def retrieve(self, query):
        embedding = self.model.encode([query], normalize_embeddings=True).tolist()[0]
        result = self.collection.query(query_embeddings=[embedding], n_results=3, include=["documents", "metadatas", "distances"])
        return [{"id": result["ids"][0][i], "document_id": result["metadatas"][0][i]["document_id"], "text": result["documents"][0][i], "distance": result["distances"][0][i]} for i in range(len(result["ids"][0]))]

store = PolicyStore()

def mock_mode():
    return os.getenv("MOCK_LLM", "1") != "0"

def classify_intent(state):
    query = state["query"].lower()
    return {"intent": "policy_question" if any(k in query for k in KEYWORDS) else "general_question"}

def real_llm(prompt):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is required when MOCK_LLM=0.")
    response = requests.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, json={"model": os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), "messages": [{"role": "user", "content": prompt}], "temperature": 0}, timeout=30)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]

def parse_real_output(prompt, sources):
    last_error = None
    for _ in range(3):
        try:
            data = json.loads(real_llm(prompt))
            return AnswerResponse.model_validate(data).model_dump()
        except Exception as exc:
            last_error = exc
            prompt += "\nReturn valid JSON with exactly answer, sources, and confidence."
    return {"answer": f"Error: real LLM output could not be validated after 3 attempts: {last_error}", "sources": sources, "confidence": 0.0}

def retrieve_and_answer(state):
    retrieved = store.retrieve(state["query"])
    sources = [x["id"] for x in retrieved]
    if mock_mode():
        return {"answer": f"Based on the retrieved context: {retrieved[0]['text'][:200]}", "sources": sources, "confidence": 1.0}
    context = "\n\n".join(f"[{x['id']}] {x['text']}" for x in retrieved)
    prompt = PROMPT_TEMPLATE.format(context=context, question=state["query"])
    return parse_real_output(prompt, sources)

def direct_answer(state):
    if mock_mode():
        return {"answer": "I can only answer questions about Zepto policies right now.", "sources": [], "confidence": 1.0}
    prompt = PROMPT_TEMPLATE.format(context="No policy retrieval was requested for this general question.", question=state["query"])
    result = parse_real_output(prompt, [])
    result["sources"] = []
    return result

def route(state):
    return "retrieve_and_answer" if state["intent"] == "policy_question" else "direct_answer"

builder = StateGraph(GraphState)
builder.add_node("classify_intent", classify_intent)
builder.add_node("retrieve_and_answer", retrieve_and_answer)
builder.add_node("direct_answer", direct_answer)
builder.add_edge(START, "classify_intent")
builder.add_conditional_edges("classify_intent", route, {"retrieve_and_answer": "retrieve_and_answer", "direct_answer": "direct_answer"})
builder.add_edge("retrieve_and_answer", END)
builder.add_edge("direct_answer", END)
graph = builder.compile()

def ask_query(query):
    state = graph.invoke({"query": query})
    return AnswerResponse.model_validate({"answer": state["answer"], "sources": state.get("sources", []), "confidence": state.get("confidence", 1.0)})

app = FastAPI(title="Zepto Support Assistant")

@app.post("/ask", response_model=AnswerResponse)
def ask(request: AskRequest):
    return ask_query(request.query)
