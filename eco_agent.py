from langchain.tools import tool
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, END

# -----------------------------
# Load LLM
# -----------------------------
llm = ChatOllama(model="llama3.1:8b", temperature=0.2)

# -----------------------------
# Load Vector DB
# -----------------------------
db = Chroma(
    persist_directory="chroma_db",
    embedding_function=None
)

# -----------------------------
# RAG Tool
# -----------------------------
@tool
def retrieve_ecology(query: str) -> str:
    """Retrieve ecological knowledge from the vector database."""
    docs = db.similarity_search(query, k=4)
    if not docs:
        return "No ecological data found."
    return "\n".join([d.page_content for d in docs])

tools = [retrieve_ecology]

# -----------------------------
# Agent State
# -----------------------------
class AgentState(dict):
    pass

# -----------------------------
# LLM Node
# -----------------------------
def llm_node(state: AgentState):
    response = llm.invoke(state["input"])
    return AgentState({"output": response})

# -----------------------------
# Build Graph (LOOPING)
# -----------------------------
graph = StateGraph(AgentState)

graph.add_node("llm", llm_node)

# Loop back to LLM instead of ending
graph.set_entry_point("llm")
graph.add_edge("llm", "llm")  # LOOP

agent = graph.compile()

# -----------------------------
# Chat Loop
# -----------------------------
def chat():
    print("Eco‑Restoration Agent Ready.")
    print("Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["quit", "exit"]:
            print("Goodbye.")
            break

        result = agent.invoke({"input": user_input})
        print("\nAgent:", result["output"], "\n")

if __name__ == "__main__":
    chat()
