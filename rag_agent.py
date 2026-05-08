import os
import sys
from typing import TypedDict, Annotated # for defining dict with named keys and expected types to define agent state
from dotenv import load_dotenv
import chromadb
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END # core langgraph building blocks

## load environment variables
load_dotenv()

## define a token tracker to track token usage and estimate cost
class TokenTracker:
    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
    def add(self, response):
        usage = getattr(response, "usage_metadata", {}) or {}
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)
    def estimate_cost(self):
        input_cost = (self.input_tokens / 1000000) * 0.59
        output_cost = (self.output_tokens / 1000000) * 0.79
        return input_cost, output_cost, input_cost + output_cost

## define agent state
class AgentState(TypedDict):
    question: str           # user's original question
    rewritten_question: str # rephrased version for retry
    documents: list[str]    # chunks retrieved from ChromaDB
    answer: str             # generated answer
    grade: str              # "pass" or "fail"
    retry_count: int        # attempted retries
    token_tracker: TokenTracker

## initialise LLM and Vector Store
llm = ChatGroq(
    model="llama-3.3-70b-versatile", # groq reccomended general-purpose model
    temperature=0, # as deterministic as possible (factual answers)
    api_key=os.environ.get("GROQ_API_KEY")
)

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="knowledge_base",
    metadata={"hnsw:space": "cosine"}
)

## define retrieval node
def retrieve(state: AgentState) -> AgentState:
    """Search ChromaDB for documents relevant to the current question."""
    question = state.get("rewritten_question") or state["question"]

    print(f"\n[RETRIEVE] Searching for: {question}")

    try:
        results = collection.query(
            query_texts=[question],
            n_results=3
        )
        documents = results["documents"][0]
        print(f"[RETRIEVE] Found {len(documents)} chunks.")
    except Exception as error:
        print(f"[RETRIEVE] ChromaDB query failed: {error}")
        documents = []

    return {**state, "documents": documents}

## define generate node
def generate(state: AgentState) -> AgentState:
    """Generate an answer using retrieved documents as context."""
    question = state.get("rewritten_question") or state["question"]
    documents = state.get("documents", [])
    print(f"\n[GENERATE] Generating answer for: {question}")

    if not documents:
        return {**state, "answer": "No relevant documents were found."}
    
    context = "\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(documents)])
    # double newline join helps llm differentiate start/end of chunks

    system_prompt = """You are a helpful assistant that answers questions based strictly on the provided documents.
    If the documents do not contain enough information to answer the question, say so honestly.
    Do not use any knowledge outside of the provided documents."""

    user_prompt = f"""Documents: 
{context}

Question: 
{question}

Answer based only on the documents above."""
    
    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])
        state["token_tracker"].add(response)
        answer = response.content
        print(f"[GENERATE] Answer generated ({len(answer)} chars).")
    except Exception as error:
        print(f"[GENERATE] LLM call failed: {error}")
        answer = "An error occured while generating the answer."

    return {**state, "answer": answer}

## define grading node
def grade_answer(state: AgentState) -> AgentState:
    """Grade whether or not the answer is properly grounded in the retrieved documents."""
    question = state["question"]
    documents = state.get("documents", [])
    answer = state.get("answer", "")

    print(f"\n[GRADE] Evalutating answer quality...")

    context = "\n\n".join(documents) if documents else "No documents."

    grading_prompt = f"""You are a strict grader evaluating wether an answer is grounded in the provided documents.

Documents:
{context}

Question:
{question}

Answer:
{answer}

Evaluate this answer on these criteria:
1. Is the answer directly supported by the information in the documents?
2. Does the answer avoid any information not found in the documents?

Respond with ONLY one word: PASS or FAIL.
PASS means the answer is well supported by the information in the documents and does not use outside information.
"""
    try:
        response = llm.invoke([HumanMessage(content=grading_prompt)])
        state["token_tracker"].add(response)
        grade_raw = response.content.strip().upper()
        grade = "pass" if "PASS" in grade_raw else "fail"
        print(f"[GRADE] Result: {grade.upper()}")
    except Exception as error:
        print(f"[GRADE] Error during grading: {error}")
        grade = "fail"

    return {**state, "grade": grade}

## define rewrite node
def rewrite_question(state: AgentState) -> AgentState:
    """Rephrase the user question to improve retrieval. Max 2 retries."""
    original = state["question"]
    retry = state["retry_count"]

    print(f"\n[REWRITE] Attempting rewrite #{retry + 1}")

    rewrite_prompt = f"""
Rewrite the following question to improve document retrieval.
Keep the meaning the same, but try a different angle or phrasing.

Original Question:
{original}

Provide ONLY the rewritten question.
"""
    try:
        response = llm.invoke([HumanMessage(content=rewrite_prompt)])
        state["token_tracker"].add(response)
        rewritten = response.content.strip()
        print(f"[REWRITE] New question: {rewritten}")
    except Exception as error:
        print(f"[REWRITE] LLM rewrite failed: {error}")
        rewritten = original #graceful fallback

    return {**state, "rewritten_question": rewritten, "retry_count": retry+1}

## define fail handler
def fail_handler(state: AgentState) -> AgentState:
    print(f"\n[FAIL] Max retries reached. Returning fallback answer.")
    fallback = "I'm sorry, I could not find enough information in the documents to answer your question."
    return {**state, "answer": fallback}

## define routing logic
def grade_router(state: AgentState):
    if state["grade"] == "pass":
        return "finish"
    if state["retry_count"] >= 2:
        return "fail_out"
    return "retry" #for conditional edge in grading

## build LangGraph
# build graph
workflow = StateGraph(AgentState)

# add nodes
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)
workflow.add_node("grade", grade_answer)
workflow.add_node("rewrite", rewrite_question)
workflow.add_node("fail_handler", fail_handler)

# start at retrieve
workflow.set_entry_point("retrieve")

# normal flow
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "grade")

# conditional routing after grade
workflow.add_conditional_edges(
    "grade",
    grade_router,
    {
        "finish": END,
        "retry": "rewrite",
        "fail_out": "fail_handler"
    }
)

# after rewrite, return to retrieve
workflow.add_edge("rewrite", "retrieve")
# after fail, end
workflow.add_edge("fail_handler", END)

app = workflow.compile()

## define question process
def ask(question: str):
    initial_state: AgentState = {
        "question": question,
        "rewritten_question": "",
        "documents": [],
        "answer": "",
        "grade": "",
        "retry_count": 0,
        "token_tracker": TokenTracker()
    }
    result = app.invoke(initial_state)
    return result["answer"], result["token_tracker"]

## main run
if __name__ == "__main__":
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = input("Enter your question: ")

    print(f"\n[QUESTION] {question}")
    answer, tracker = ask(question)
    print(f"\n[FINAL ANSWER]\n")
    print(answer)

    input_cost, output_cost, total_cost = tracker.estimate_cost()

    print("\n[TOKEN USAGE]")
    print(f"Input tokens:  {tracker.input_tokens}")
    print(f"Output tokens: {tracker.output_tokens}")

    print("\n[ESTIMATED COST (Production Tier)]")
    print(f"Input cost:  ${input_cost:.6f}")
    print(f"Output cost: ${output_cost:.6f}")
    print(f"Total cost:  ${total_cost:.6f}")

