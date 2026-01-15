import os
import json
import operator
from typing import TypedDict, Annotated, List, Dict, Any, Union

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()

# --- Configuration & Setup ---

LLM_MODEL = "gemini-2.5-flash"

# Initialize LLM
llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)

# Initialize Embeddings
# Using Fake Embeddings to avoid hitting Google API quota during dev/test
from langchain_core.embeddings import FakeEmbeddings
embeddings = FakeEmbeddings(size=768)

# --- 1. Knowledge Base & RAG Setup ---

def setup_rag():
    """Loads the knowledge base and creates a retriever."""
    if not os.path.exists("knowledge_base.json"):
        raise FileNotFoundError("knowledge_base.json not found!")

    with open("knowledge_base.json", "r") as f:
        data = json.load(f)
    
    docs = []
    # Process Products
    for product in data.get("products", []):
        content = f"Product: {product['name']}\nPrice: {product['price']}\nFeatures: {', '.join(product['features'])}"
        docs.append(Document(page_content=content, metadata={"source": "pricing"}))
    
    # Process Policies
    for policy in data.get("policies", []):
        content = f"Policy: {policy['name']}\nDetails: {policy['description']}"
        docs.append(Document(page_content=content, metadata={"source": "policy"}))

    # Create Retriever (using local Chroma persistence for simplicity to avoid re-indexing every run in dev)
    # For this task, we can use ephemeral if persistence is tricky, but let's try to keep it simple.
    vectorstore = Chroma.from_documents(
        documents=docs, 
        embedding=embeddings,
        collection_name="autostream_kb"
    )
    return vectorstore.as_retriever()

# Initialize global retriever
retriever = setup_rag()

# --- 2. Tools ---

def mock_lead_capture(name: str, email: str, platform: str):
    """Captures lead information."""
    print(f"\n[TOOL CALL] Lead captured successfully: {name}, {email}, {platform}\n")
    return "Success"

# --- 3. State Definition ---

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    intent: str
    lead_info: Dict[str, Union[str, None]] # Keys: name, email, platform

def get_initial_lead_info():
    return {"name": None, "email": None, "platform": None}

# --- 4. Nodes ---

def detect_intent_node(state: AgentState):
    """Classifies user intent based on the conversation history."""
    messages = state['messages']
    # Look at the last message primarily, but keep context in mind? 
    # For this specific task, just the last user message is often enough for the switch.
    last_user_msg = messages[-1].content if isinstance(messages[-1], HumanMessage) else messages[-1].content
    
    system_prompt = """
    You are an intent classifier for AutoStream, a video editing SaaS.
    Classify the user's latest message into one of these three categories:
    
    1. CASUAL_GREETING: e.g., "Hi", "Hello", "Good morning".
    2. PRODUCT_INQUIRY: Questions about pricing, features, plans, support, refunds.
    3. HIGH_INTENT: Expressions of interest to buy, sign up, or try a specific plan (especially Pro).
    
    Return ONLY the category name: CASUAL_GREETING, PRODUCT_INQUIRY, or HIGH_INTENT.
    """
    
    msg = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=last_user_msg)
    ]
    response = llm.invoke(msg)
    intent = response.content.strip().upper()
    
    # Fallback/Safety
    valid_intents = ["CASUAL_GREETING", "PRODUCT_INQUIRY", "HIGH_INTENT"]
    if intent not in valid_intents:
        intent = "PRODUCT_INQUIRY" # Default fallthrough
        
    return {"intent": intent}

def greeting_node(state: AgentState):
    return {"messages": [AIMessage(content="Hello! Welcome to AutoStream. I can help you with our automated video editing tools and pricing. How can I assist you today?")]}

def rag_node(state: AgentState):
    last_user_msg = state['messages'][-1].content
    
    # Retrieve relevant docs
    docs = retriever.invoke(last_user_msg)
    context = "\n\n".join([d.page_content for d in docs])
    
    system_prompt = f"""
    You are a helpful assistant for AutoStream. Answer the user's question using the following context.
    If the answer is not in the context, politely say you don't know but can help with pricing and basic features.
    
    Context:
    {context}
    """
    
    msg = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=last_user_msg)
    ]
    response = llm.invoke(msg)
    return {"messages": [response]}

def lead_capture_node(state: AgentState):
    """
    Manages the lead capture dialogue.
    Checks what info is missing, asks for it, or calls the tool if complete.
    """
    messages = state['messages']
    last_msg = messages[-1].content
    current_info = state.get("lead_info", get_initial_lead_info())
    
    # 1. Extraction Step (if the last message was from Human)
    if isinstance(messages[-1], HumanMessage):
        extraction_prompt = f"""
        Extract the following information from the user's message if present:
        - Name
        - Email
        - Creator Platform (YouTube, Instagram, TikTok, etc.)
        
        Current known info: {json.dumps(current_info)}
        
        Return a JSON object with keys "name", "email", "platform". 
        Values should be the extracted string or null if not found in THIS specific message.
        Do not overwrite existing known info with null.
        """
        
        try:
            # We use a simple generation for extraction. 
            # Ideally use with_structured_output if available, but staying generic here.
            response = llm.invoke([SystemMessage(content=extraction_prompt), HumanMessage(content=last_msg)])
            content = response.content.strip()
            # Cleanup markdown json code blocks if present
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
                
            extracted = json.loads(content)
            
            # Update state
            for key in ["name", "email", "platform"]:
                if extracted.get(key):
                    current_info[key] = extracted[key]
        except:
            # Fallback - just continue without updating if parsing fails
            pass

    # 2. Check for completeness
    missing = [k for k, v in current_info.items() if not v]
    
    if not missing:
        # All info collected!
        mock_lead_capture(current_info['name'], current_info['email'], current_info['platform'])
        return {
            "lead_info": current_info,
            "messages": [AIMessage(content=f"Thanks {current_info['name']}! I've signed you up for the Pro plan trial with your {current_info['platform']} channel. Check your email at {current_info['email']} for details.")]
        }
    
    # 3. Ask for missing info
    next_ask = missing[0]
    ask_prompts = {
        "name": "Great choice! To get started, could you please tell me your full name?",
        "email": f"Thanks {current_info.get('name')}. What's the best email address to send your account details to?",
        "platform": "One last thing - which creator platform do you primarily use (e.g., YouTube, Instagram)?"
    }
    
    return {
        "lead_info": current_info,
        "messages": [AIMessage(content=ask_prompts[next_ask])]
    }


# --- 5. Graph Construction ---

def route_intent(state: AgentState):
    intent = state['intent']
    if intent == "CASUAL_GREETING":
        return "greeting"
    elif intent == "HIGH_INTENT":
        return "lead_capture"
    else:
        return "rag"

def route_lead_capture(state: AgentState):
    # If lead capture is finished (no missing info), we could technically end or go back to main loop.
    # But for this simple flow, we usually just END after success.
    # However, if it's still missing info, we need to return END so the user can reply.
    # Wait, in LangGraph, if we return END, the graph execution stops and waits for user input?
    # No, END means the turn is over.
    return END

workflow = StateGraph(AgentState)

# Add Nodes
# Removed duplicate conditional edges definition.
# The correct logic is applied later with the improved node.

# Edges from nodes to END
workflow.add_edge("greeting", END)
workflow.add_edge("rag", END)

# Lead Capture needs to loop if it's not done? 
# Actually, LangGraph execution happens for *one turn*.
# The user speaks -> Graph runs -> Agent speaks -> END.
# So "lead_capture" should just process text -> update state -> output question -> END.
# Next time user speaks, we need to make sure we go BACK to lead_capture if we are in that 'mode'.
# BUT detect_intent runs every time.
# If I am in the middle of lead capture, "My name is Bob" might look like... what?
# "My name is Bob" -> Detect Intent might say "CASUAL_GREETING" or "PRODUCT_INQUIRY" incorrectly.
# FIX: unique behavior for lead capture "mode".
# If `lead_info` has data but is incomplete, we should probably force stick to lead_capture?
# Let's adjust detect_intent logic or the graph routing.

def smart_route_intent(state: AgentState):
    # Check if we are already in a lead capture flow
    lead_info = state.get("lead_info", {})
    # If we have started collecting (some fields set) but not all (some fields None), 
    # and the last intent wasn't explicitly cancelling (not handled here), 
    # we should assume we remain in lead_capture.
    
    # Check if any field is set (meaning we started) AND any field is missing (meaning not done)
    has_some = any(lead_info.values())
    is_missing = any(v is None for v in lead_info.values())
    
    if has_some and is_missing:
        return "lead_capture"
        
    # Standard routing
    intent = state['intent']
    if intent == "CASUAL_GREETING":
        return "greeting"
    elif intent == "HIGH_INTENT":
        return "lead_capture"
    else:
        return "rag"

# Update the conditional edge to use the smarter router
# We need to make sure detect_intent_node preserves the detected intent, 
# but the ROUTER decides where to go based on state + intent.

# Removed incorrect set_conditional_entry_point call.


# Let's revert to: Entry -> DetectIntent -> Router.
# But "DetectIntent" overwrites intent.
# We need the router to check `lead_info` FIRST.
# If we are in lead capture flow, we might skip full intent detection or ignore it.

# Improved Detect Intent Node
def improved_detect_intent_node(state: AgentState):
    lead_info = state.get("lead_info", {"name": None, "email": None, "platform": None})
    has_some = any(lead_info.values())
    is_missing = any(v is None for v in lead_info.values())
    
    # If we are in the middle of capturing, strictly speaking we don't *need* to detect intent,
    # we just pass through. BUT the user might say "Cancel" or "Actually how much is it?".
    # For this strict requirement, let's assume if we are in flow, we go to lead capture.
    
    if has_some and is_missing:
         return {"intent": "HIGH_INTENT"} # Force stay in flow
         
    # Otherwise run normal detection
    return detect_intent_node(state)

workflow.add_node("detect_intent", improved_detect_intent_node)
workflow.add_node("greeting", greeting_node)
workflow.add_node("rag", rag_node)
workflow.add_node("lead_capture", lead_capture_node)

workflow.set_entry_point("detect_intent")

# Re-add edges because I messed with the logic explanation above
workflow.add_conditional_edges(
    "detect_intent",
    route_intent, # The simple router is fine now that the Node forces HIGH_INTENT
    {
        "greeting": "greeting",
        "rag": "rag",
        "lead_capture": "lead_capture"
    }
)

workflow.add_edge("lead_capture", END)

# Compile
app = workflow.compile()

# CLI Runner for testing
if __name__ == "__main__":
    print("AutoStream Agent Started. Type 'quit' to exit.")
    conversation_state = {"messages": [], "lead_info": {"name": None, "email": None, "platform": None}}
    
    while True:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit"]:
            break
            
        conversation_state["messages"].append(HumanMessage(content=user_input))
        
        # Run graph
        result = app.invoke(conversation_state)
        
        # Get latest AI message
        ai_msg = result["messages"][-1]
        print(f"Agent: {ai_msg.content}")
        
        # Update our local state tracker for the loop
        conversation_state = result 

