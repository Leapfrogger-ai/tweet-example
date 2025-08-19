#!/usr/bin/env python3
"""
LangServe FastAPI Server for News Tweet Agent

This file creates a REST API server using LangServe that exposes our LangChain agent
as HTTP endpoints. LangServe automatically handles:
- Converting LangChain chains/agents to REST APIs
- Request/response serialization 
- Streaming responses
- OpenAPI documentation generation
- Built-in LangSmith tracing integration

Architecture:
1. We extract the agent logic from react_agent.py into reusable functions
2. LangServe wraps our agent and creates FastAPI endpoints
3. The server runs on localhost:8000 with automatic docs at /docs
4. LangSmith automatically traces all agent executions via environment variables
"""

import os
from dotenv import load_dotenv

# LangChain imports for building the agent
from langchain.agents import create_react_agent, AgentExecutor
from langchain.prompts import PromptTemplate
from langchain.tools import Tool
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.chains import LLMMathChain

# LangServe imports for creating the API server
from langserve import add_routes
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.runnables import RunnableLambda

# Load environment variables from .env file
# This includes API keys and LangSmith configuration
load_dotenv()

def create_tweet_agent():
    """
    Creates and returns a configured tweet generation agent.
    
    This function encapsulates all the agent setup logic so it can be reused
    by both the CLI version (react_agent.py) and the API server.
    
    Returns:
        AgentExecutor: A LangChain agent that can generate tweets from news
    """
    
    # Initialize the news search tool using Tavily API
    # Tavily provides real-time web search capabilities
    tavily_search = TavilySearchResults(
        max_results=3,  # Limit to top 3 results for tweet generation
        # API key loaded from environment via TAVILY_API_KEY
    )
    
    # Initialize the language model for the agent
    # We use GPT-3.5-turbo for cost efficiency and good performance
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0,  # Deterministic responses for consistent tweet quality
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # Initialize the built-in calculator tool
    # LLMMathChain provides safe mathematical calculations using the LLM
    llm_math = LLMMathChain.from_llm(llm=llm)
    
    # Define the tools available to our agent
    # Each tool has a name, function, and description for the agent to understand when to use it
    tools = [
        Tool(
            name="NewsSearch",
            func=tavily_search.run,  # The actual function to call
            description="Use this tool to search for current news and information on any topic. Input should be a news search query."
        ),
        Tool(
            name="Calculator", 
            func=llm_math.run,  # Built-in safe calculator
            description="Use this tool to perform mathematical calculations. Input should be a mathematical expression."
        )
    ]
    
    # Define the agent's prompt template
    # This tells the agent how to behave and format its responses
    prompt_template = """You are a creative tweet writing assistant that creates engaging tweets based on current news. Your job is to:
1. Search for the latest news on requested topics by the user
2. Create 3 engaging, witty, and viral-worthy tweets based on the top 3 news stories
3. Make tweets that are informative yet shareable

You have access to the following tools:

{tools}

Use the following format:

Tweet Request: the news topic or type of tweets requested
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now have the news information needed
Final Answer: 3 creative, engaging tweets (each max 280 characters) based on the top 3 news stories, formatted as:

Tweet 1: [tweet content]
Tweet 2: [tweet content] 
Tweet 3: [tweet content]

Guidelines:
- Always search for current news first using NewsSearch
- Keep each tweet under 280 characters
- Make them engaging and shareable
- Use relevant hashtags when appropriate
- Be informative but entertaining
- Base tweets on real, current news stories

Begin!

Tweet Request: {input}
Thought:{agent_scratchpad}"""
    
    # Create the prompt template object
    # LangChain uses this to format the agent's instructions
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["input", "agent_scratchpad"],  # Variables that will be filled in
        partial_variables={
            # Pre-populate tool information so the agent knows what's available
            "tools": "\n".join([f"{tool.name}: {tool.description}" for tool in tools]),
            "tool_names": ", ".join([tool.name for tool in tools])
        }
    )
    
    # Create the ReAct agent
    # ReAct = Reasoning + Acting - the agent thinks about what to do, then acts
    agent = create_react_agent(llm, tools, prompt)
    
    # Wrap the agent in an executor
    # The executor handles tool calling, error handling, and response formatting
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,  # Enable detailed logging for debugging
        handle_parsing_errors=True,  # Gracefully handle malformed agent responses
        # LangSmith tracing is automatically enabled via environment variables
    )
    
    return agent_executor

def create_app():
    """
    Creates and configures the FastAPI application with LangServe routes.
    
    This function:
    1. Creates a FastAPI app instance
    2. Adds CORS middleware for web browser compatibility
    3. Creates our tweet agent
    4. Uses LangServe to add REST API routes for the agent
    
    Returns:
        FastAPI: Configured FastAPI application ready to serve
    """
    
    # Create the FastAPI application
    # This is the web framework that will serve our API
    app = FastAPI(
        title="News Tweet Agent API",
        description="A LangChain agent that generates tweets based on current news",
        version="1.0.0",
    )
    
    # Add CORS middleware to allow web browsers to call our API
    # This is necessary for Streamlit (or any web frontend) to communicate with our server
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # In production, specify exact origins for security
        allow_credentials=True,
        allow_methods=["*"],  # Allow all HTTP methods (GET, POST, etc.)
        allow_headers=["*"],  # Allow all headers
    )
    
    # Create our tweet generation agent
    agent_executor = create_tweet_agent()
    
    # Wrap the agent executor to handle the input format correctly
    # AgentExecutor expects {"input": "..."} but LangServe may send different formats
    def tweet_agent_wrapper(inputs):
        # Extract the input text from various possible formats
        if isinstance(inputs, dict):
            if "input" in inputs:
                input_text = inputs["input"]
            elif "question" in inputs:
                input_text = inputs["question"]
            else:
                # Fallback: use the first value in the dict
                input_text = next(iter(inputs.values())) if inputs else ""
        else:
            input_text = str(inputs)
        
        # Call the agent executor with the correct format
        result = agent_executor.invoke({"input": input_text})
        return result
    
    # Convert function to a Runnable for LangServe compatibility
    runnable_wrapper = RunnableLambda(tweet_agent_wrapper)
    
    # Use LangServe to add REST API routes for our agent
    # This automatically creates several endpoints:
    # - POST /tweet-agent/invoke - Single invocation
    # - POST /tweet-agent/stream - Streaming responses  
    # - POST /tweet-agent/batch - Batch processing
    # - GET /tweet-agent/playground - Interactive web UI for testing
    add_routes(
        app,
        runnable_wrapper,  # Use our Runnable wrapper
        path="/tweet-agent",  # Base path for all agent endpoints
        # LangSmith tracing is automatically enabled for all routes
        # Each API call will create a trace in LangSmith with a unique run_id
    )
    
    # Add a health check endpoint
    # Useful for monitoring and ensuring the server is running
    @app.get("/health")
    async def health_check():
        """Simple health check endpoint"""
        return {"status": "healthy", "message": "News Tweet Agent API is running"}
    
    return app

# Create the FastAPI application
# This will be used by uvicorn (the ASGI server) to run our API
app = create_app()

if __name__ == "__main__":
    """
    Development server entry point.
    
    In production, you would typically use: uvicorn server:app --host 0.0.0.0 --port 8000
    For development, this allows running the server directly with: python server.py
    """
    import uvicorn
    
    print("🚀 Starting News Tweet Agent API Server...")
    print("📋 API Documentation: http://localhost:8000/docs")
    print("🎮 Agent Playground: http://localhost:8000/tweet-agent/playground")
    print("❤️  Health Check: http://localhost:8000/health")
    print("\n🔍 LangSmith Tracing: Enabled (check your LangSmith dashboard)")
    print("📊 Project: tweeter")
    
    # Start the development server
    # reload=True automatically restarts the server when code changes
    uvicorn.run(
        "server:app",  # Module:application format
        host="0.0.0.0",  # Listen on all network interfaces
        port=8000,  # Standard port for development APIs
        reload=True,  # Auto-reload on code changes (development only)
    )