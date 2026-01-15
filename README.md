# AutoStream AI Agent

A Conversational AI Agent for AutoStream (a SaaS video editing tool). Built with **LangGraph** and **Google Gemini**, this agent handles greetings, answers pricing/policy questions using RAG, and captures lead information for high-intent users.

## Features

- **Intent Identification**: Classifies user messages as Greeting, Product Inquiry, or High Intent.
- **RAG-Powered Knowledge Base**: Retrieves accurate pricing and policy info from a local knowledge base.
- **Lead Capture Workflow**: systematically collects Name, Email, and Platform before calling a mock API.
- **State Management**: Maintains conversation context and collected data slots using LangGraph.

## Project Structure

- `agent.py`: Main agent logic (Graph, Nodes, Tools).
- `knowledge_base.json`: Data source for RAG.
- `requirements.txt`: Python dependencies.
- `test_agent.py`: Script to verify the Full Conversation flow.

## How to Run Locally

1. **Clone the repository** (or navigate to the project folder).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Set up Environment Variables**:
   Create a `.env` file and add your Google API key:
   ```
   GOOGLE_API_KEY=your_api_key_here
   ```
4. **Run the Agent**:
   ```bash
   python agent.py
   ```
   Interact with the agent in the terminal. Type `quit` to exit.

## Architecture Explanation

### Why LangGraph?
We chose **LangGraph** over AutoGen because:
- **Control**: LangGraph provides fine-grained control over the conversational state machine (DAG), which is crucial for the strict "Lead Capture" slot-filling requirement.
- **State Management**: It naturally handles `AgentState` (messages, intent, extracted data) across turns, making it easy to persist context ("memory") without complex external databases for a prototype.
- **Modularity**: Nodes (RAG, Intent, Lead Capture) are isolated functions, making the code testable and extensible.

### State Management
State is managed using a `TypedDict` (`AgentState`). 
- **Messages**: Stores the conversation history (`List[BaseMessage]`).
- **Intent**: Stores the current classification of the user's goal.
- **Lead Info**: A dictionary (`name`, `email`, `platform`) that tracks collected data points. 
The graph passes this state between nodes, ensuring that extracted information persists until the lead capture is complete.

## WhatsApp Deployment Integration

To integrate this agent with WhatsApp using Webhooks:

1. **WhatsApp Business API**: Create an app in the Meta Developer Portal and get a phone number ID.
2. **Webhook Endpoint**: Host the agent using a web framework (e.g., FastAPI, Flask) and expose a POST endpoint (e.g., `/webhook`).
3. **Receive Messages**: Configure the WhatsApp Webhook to send `messages` events to your URL.
4. **Processing**:
   - Extract the `from` phone number and `text.body` from the JSON payload.
   - Use the **phone number as the `thread_id`** in LangGraph's checkpointer (e.g., `MemorySaver` or `PostgresSaver`) to persist the session for that user.
   - `app.invoke(..., config={"configurable": {"thread_id": phone_number}})`
5. **Reply**:
   - Take the agent's response text.
   - Send a POST request to the WhatsApp API (`https://graph.facebook.com/v17.0/{phone_number_id}/messages`) to deliver the reply.

## Configuration Notes

- **Model**: This agent is configured to use `gemini-2.5-flash`.
- **Embeddings**: `agent.py` uses `FakeEmbeddings` to avoid hitting Google's embedding API quota during testing (`429 RESOURCE_EXHAUSTED`). 
  - To use real embeddings, uncomment `GoogleGenerativeAIEmbeddings` in `agent.py` and comment out the `FakeEmbeddings` lines.
