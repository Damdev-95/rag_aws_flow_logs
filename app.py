import streamlit as st
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- 0. Load Configuration ---
load_dotenv()

ENV_API_KEY = os.getenv("OPENAI_API_KEY")

# --- 1. Parser Function ---
def parse_vpc_logs(log_lines):
    """Converts raw VPC flow log lines into LangChain Documents."""
    documents = []
    protocols = {"6": "TCP", "17": "UDP", "1": "ICMP"}
    
    for line in log_lines:
        line = line.strip()
        if not line or line.startswith("version"): 
            continue 
            
        parts = line.split()
        if len(parts) < 14:
            continue 
            
        proto = protocols.get(parts[7], f"Protocol({parts[7]})")
        description = (
            f"Network event: {parts[12]} action. "
            f"Source {parts[3]} sent {parts[9]} packets ({parts[8]} bytes) "
            f"to destination {parts[4]} via {proto} on port {parts[6]}."
        )
        
        metadata = {
            "source_ip": parts[3],
            "dest_ip": parts[4],
            "dest_port": parts[6],
            "action": parts[12],
            "timestamp": parts[10]
        }
        documents.append(Document(page_content=description, metadata=metadata))
        
    return documents

# --- 2. Streamlit UI Setup ---
st.set_page_config(page_title="VPC Flow Log RAG", page_icon="🕵️‍♂️", layout="wide")
st.title("VPC Flow Log Analyzer")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

# --- 3. Sidebar: Configuration & Upload ---
with st.sidebar:
    st.header("Settings")
    
    # If key is in .env, use it. Otherwise, show input.
    api_key_input = st.text_input(
        "OpenAI API Key", 
        value=ENV_API_KEY if ENV_API_KEY else "", 
        type="password",
        help="Loaded from .env if available."
    )
    
    st.divider()
    st.header("Data Ingestion")
    uploaded_file = st.file_uploader("Upload VPC Flow Logs (.txt)", type=["txt"])
    
    if st.button("Build Knowledge Base", use_container_width=True):
        if not api_key_input:
            st.error("Missing API Key!")
        elif not uploaded_file:
            st.error("Please upload a log file first.")
        else:
            with st.spinner("Processing logs into vectors..."):
                os.environ["OPENAI_API_KEY"] = api_key_input
                
                log_data = uploaded_file.getvalue().decode("utf-8").split("\n")
                docs = parse_vpc_logs(log_data)
                
                if docs:
                    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
                    st.session_state.vector_db = Chroma.from_documents(
                        documents=docs, 
                        embedding=embeddings
                    )
                    st.success(f"Indexed {len(docs)} network events!")
                else:
                    st.error("No valid log lines found in file.")

# --- 4. Main Chat Interface ---
# Display history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Ask about your network (e.g., 'What IPs were rejected?')"):
    if not st.session_state.vector_db:
        st.warning("Please upload and process logs in the sidebar first.")
        st.stop()
    
    active_key = api_key_input or ENV_API_KEY
    if not active_key:
        st.error("No API key provided.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- 5. RAG Execution ---
    with st.chat_message("assistant"):
        with st.spinner("Analyzing traffic patterns..."):
            os.environ["OPENAI_API_KEY"] = active_key
            llm = ChatOpenAI(model="gpt-4o", temperature=0) # Upgraded to 4o for better reasoning
            
            system_prompt = (
                "You are an expert Cloud Security Engineer. Use the retrieved VPC Flow Logs "
                "to answer questions. Be technical, concise, and highlight specific IP addresses "
                "or ports if found. If the answer isn't in the logs, state that clearly.\n\n"
                "Context:\n{context}"
            )
            
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{input}")
            ])
            
            # Retrieval Logic
            retriever = st.session_state.vector_db.as_retriever(search_kwargs={"k": 15})
            document_chain = create_stuff_documents_chain(llm, prompt_template)
            rag_chain = create_retrieval_chain(retriever, document_chain)
            
            # Execute
            response = rag_chain.invoke({"input": prompt})
            answer = response["answer"]
            
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})