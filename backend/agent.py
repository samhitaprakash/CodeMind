import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from retrieval import retrieve

load_dotenv()

def create_llm():
    return ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.3-70b-versatile",
        temperature=0.2
    )

def format_context(chunks: list[dict]) -> str:
    context = ""
    for i, chunk in enumerate(chunks):
        context += f"\n--- Chunk {i+1} from {chunk['file']} (lines {chunk['start_line']}-{chunk['end_line']}) ---\n"
        context += chunk['text']
        context += "\n"
    return context

def ask(query: str, chat_history: list = []) -> str:
    chunks = retrieve(query, top_k=5)
    context = format_context(chunks)

    system_prompt = f"""You are CodeMind, an expert AI assistant that helps developers understand codebases.

You have been given relevant code chunks from the repository to answer the user's question.
Always reference the specific file and line numbers when explaining code.
Be concise, clear and helpful.

Here are the relevant code chunks:
{context}
"""

    messages = [SystemMessage(content=system_prompt)]

    for human, ai in chat_history:
        messages.append(HumanMessage(content=human))
        messages.append(AIMessage(content=ai))

    messages.append(HumanMessage(content=query))

    llm = create_llm()
    response = llm.invoke(messages)
    return response.content

if __name__ == "__main__":
    print("CodeMind — Chat with your codebase")
    print("Type 'exit' to quit\n")
    
    chat_history = []
    
    while True:
        query = input("You: ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue

        chunks = retrieve(query, top_k=5)    
        answer = ask(query, chat_history)
        print(f"\nCodeMind: {answer}\n")

        print("📁 Sources:")
        seen = set()
        for r in chunks:
            key = f"{r['file']} (lines {r['start_line']}-{r['end_line']})"
            if key not in seen:
                print(f"  - {key}")
                seen.add(key)
        print("-" * 50)
        
        chat_history.append((query, answer))