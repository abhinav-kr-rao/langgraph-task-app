from agent import app
from langchain_core.messages import HumanMessage
import time

def run_test():
    print("Starting AutoStream Agent Test...\n")
    
    # Define the conversation flow we want to test
    inputs = [
        "Hi there!",
        "Tell me about your pricing.",
        "That sounds good, I want to try the Pro plan for my YouTube channel.",
        "My name is Shashank.",
        "shashank@example.com", 
        "YouTube"
    ]
    
    # Initial state
    state = {"messages": [], "lead_info": {"name": None, "email": None, "platform": None}}
    
    for i, user_text in enumerate(inputs):
        print(f"User > {user_text}")
        
        # Update inputs
        state["messages"].append(HumanMessage(content=user_text))
        
        # Invoke Agent
        result = app.invoke(state)
        
        # Get response
        ai_msg = result["messages"][-1].content
        print(f"Agent > {ai_msg}\n")
        
        # Update state for next turn
        state = result
        state["messages"] = result["messages"] # Ensure messages list is carried over correctly if typings differ
        
        time.sleep(1)

if __name__ == "__main__":
    run_test()
