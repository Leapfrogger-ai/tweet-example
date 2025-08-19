#!/usr/bin/env python3
"""
Streamlit UI for News Tweet Agent

This file creates a simple web interface for our News Tweet Agent using Streamlit.
The UI communicates with our LangServe API server and collects user feedback
that gets sent to LangSmith for tracing and analytics.

Architecture:
1. Streamlit provides the web UI framework
2. HTTP requests are made to our LangServe API (running on localhost:8000)  
3. User feedback (thumbs up/down) is sent to LangSmith via the langsmith client
4. All interactions are traced and can be viewed in the LangSmith dashboard

To run this app: streamlit run streamlit_app.py
"""

import streamlit as st

# IMPORTANT: st.set_page_config() must be the first Streamlit command
st.set_page_config(
    page_title="News Tweet Generator",
    page_icon="🐦",
    layout="wide",  # Use full width of browser
    initial_sidebar_state="expanded"
)

import requests
import json
from typing import Dict, Any, Optional
from dotenv import load_dotenv
import os

# LangSmith client for sending feedback
from langsmith import Client

# Load environment variables (including LangSmith API key)
load_dotenv()

# Constants
API_BASE_URL = "http://localhost:8000"  # Where our LangServe API is running
AGENT_ENDPOINT = f"{API_BASE_URL}/tweet-agent/invoke"  # Specific endpoint for our agent

def initialize_langsmith_client() -> Optional[Client]:
    """
    Initialize the LangSmith client for sending feedback.
    
    LangSmith client allows us to:
    - Send feedback (thumbs up/down) to specific trace runs
    - Query trace information
    - Access analytics and monitoring data
    
    Returns:
        Client: LangSmith client if API key is available, None otherwise
    """
    try:
        # The Client automatically uses LANGSMITH_API_KEY from environment
        client = Client()
        return client
    except Exception as e:
        st.error(f"Failed to initialize LangSmith client: {e}")
        st.info("Feedback collection will be disabled. Check your LANGSMITH_API_KEY in .env")
        return None

def call_tweet_agent(prompt: str, conversation_history: list = None) -> Dict[str, Any]:
    """
    Make an HTTP request to our LangServe API to generate tweets.
    
    LangServe automatically creates REST endpoints for LangChain agents.
    The /invoke endpoint executes the agent once and returns the result.
    
    Args:
        prompt (str): The user's request/question
        conversation_history (list): Previous messages for context
        
    Returns:
        Dict containing the API response with agent output and run information
    """
    
    # Build context-aware prompt with conversation history
    if conversation_history and len(conversation_history) > 0:
        # Include recent conversation context (last 4-6 messages to avoid token limits)
        recent_history = conversation_history[-6:] if len(conversation_history) > 6 else conversation_history
        
        context_messages = []
        for msg in recent_history:
            if msg["role"] == "user":
                context_messages.append(f"User: {msg['content']}")
            elif msg["role"] == "assistant":
                # Truncate long assistant responses to key info
                content = msg["content"]
                if len(content) > 300:
                    content = content[:300] + "..."
                context_messages.append(f"Assistant: {content}")
        
        context = "\n".join(context_messages)
        full_prompt = f"""Previous conversation context:
{context}

Current request: {prompt}

Please respond to the current request while being aware of the conversation context above."""
    else:
        full_prompt = prompt
    
    # Prepare the request payload
    # LangServe wrapper expects both input and question fields 
    payload = {
        "input": {
            "input": full_prompt,
            "question": full_prompt  # Both fields needed for schema
        },
        "config": {},  # Optional configuration (empty for default behavior)
    }
    
    try:
        # Make POST request to LangServe endpoint
        # The endpoint automatically handles:
        # - Agent execution
        # - Tool calling (news search, calculator)
        # - Response formatting  
        # - LangSmith tracing (creates a trace with unique run_id)
        response = requests.post(
            AGENT_ENDPOINT,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=120  # Allow up to 2 minutes for agent execution (news search can be slow)
        )
        
        # Check if request was successful
        response.raise_for_status()
        
        # Parse the JSON response
        result = response.json()
        
        return result
        
    except requests.exceptions.Timeout:
        return {"error": "Request timed out. The agent is taking too long to respond."}
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to API server. Make sure the server is running on localhost:8000"}
    except requests.exceptions.HTTPError as e:
        return {"error": f"API request failed: {e}"}
    except json.JSONDecodeError:
        return {"error": "Invalid response format from API"}
    except Exception as e:
        return {"error": f"Unexpected error: {e}"}

def send_feedback_to_langsmith(client: Client, run_id: str, feedback_type: str, category: str = "general") -> bool:
    """
    Send user feedback to LangSmith for a specific trace run.
    
    This links UI interactions back to the agent execution traces,
    allowing you to see which responses users liked/disliked in different categories.
    
    Args:
        client: LangSmith client instance
        run_id: Unique identifier for the agent execution trace
        feedback_type: "positive" or "negative" 
        category: "accuracy", "safety", or "general" - the feedback dimension
        
    Returns:
        bool: True if feedback was sent successfully, False otherwise
    """
    try:
        # Convert feedback type to score
        # LangSmith uses numerical scores: 1 = thumbs up, 0 = thumbs down
        score = 1.0 if feedback_type == "positive" else 0.0
        
        # Send feedback to LangSmith with category-specific key
        # This creates a feedback record linked to the specific trace run
        client.create_feedback(
            run_id=run_id,  # Links feedback to specific agent execution
            key=f"user_rating_{category}",  # Category-specific feedback key (accuracy, safety, general)
            score=score,  # Numerical score (0-1 range typical)
            comment=f"User gave {feedback_type} feedback for {category} via Streamlit UI"  # Category-specific comment
        )
        
        return True
        
    except Exception as e:
        st.error(f"Failed to send feedback to LangSmith: {e}")
        return False

def parse_tweets_from_response(agent_output: str) -> list[str]:
    """
    Extract individual tweets from the agent's response text.
    
    The agent formats its output as:
    Tweet 1: [content]
    Tweet 2: [content]  
    Tweet 3: [content]
    
    This function parses that format into a list of tweet strings.
    
    Args:
        agent_output (str): Raw text output from the agent
        
    Returns:
        list[str]: List of individual tweet texts
    """
    tweets = []
    lines = agent_output.split('\n')
    
    for line in lines:
        # Look for lines that start with "Tweet N:"
        if line.strip().startswith('Tweet ') and ':' in line:
            # Extract everything after the colon
            tweet_content = line.split(':', 1)[1].strip()
            if tweet_content:  # Only add non-empty tweets
                tweets.append(tweet_content)
    
    return tweets

def display_message_with_feedback(role: str, content: str, run_id: str = None, langsmith_client = None):
    """
    Display a message with subtle feedback buttons in a chat-like format.
    
    Args:
        role: "user" or "assistant"
        content: The message content
        run_id: LangSmith run ID for feedback (only for assistant messages)
        langsmith_client: LangSmith client for sending feedback
    """
    
    if role == "user":
        # User message - right aligned, simple styling
        with st.container():
            st.markdown(f'<div style="text-align: right; padding: 10px; margin: 5px 0;"><strong>You:</strong> {content}</div>', 
                       unsafe_allow_html=True)
    else:
        # Assistant message - left aligned with feedback buttons
        with st.container():
            st.markdown(f'<div style="padding: 10px; margin: 5px 0; background-color: #f0f2f6; border-radius: 10px;"><strong>Assistant:</strong></div>', 
                       unsafe_allow_html=True)
            
            # Parse and display tweets if it's tweet content
            tweets = parse_tweets_from_response(content)
            
            if tweets:
                for i, tweet in enumerate(tweets, 1):
                    st.markdown(f"**Tweet {i}:**")
                    st.markdown(f"> {tweet}")
                    
                    # Character count
                    char_count = len(tweet)
                    if char_count <= 280:
                        st.caption(f"✅ {char_count}/280 characters")
                    else:
                        st.caption(f"⚠️ {char_count}/280 characters (too long!)")
                    
                    if i < len(tweets):  # Don't add divider after last tweet
                        st.markdown("---")
            else:
                # Regular text response
                st.markdown(content)
            
            # Feedback sections for Accuracy and Safety (only for assistant messages)
            if run_id and langsmith_client:
                # Initialize feedback states for this run_id
                if f"accuracy_feedback_{run_id}" not in st.session_state:
                    st.session_state[f"accuracy_feedback_{run_id}"] = None
                if f"safety_feedback_{run_id}" not in st.session_state:
                    st.session_state[f"safety_feedback_{run_id}"] = None
                
                # Create two feedback sections
                feedback_col1, feedback_col2 = st.columns(2)
                
                with feedback_col1:
                    st.caption("**Accuracy**")
                    acc_col1, acc_col2, acc_col3 = st.columns([1, 1, 3])
                    
                    with acc_col1:
                        if st.session_state[f"accuracy_feedback_{run_id}"] == "positive":
                            st.markdown(
                                '<div style="display: inline-block; padding: 6px 10px; background-color: #28a745; color: white; border-radius: 4px; font-size: 12px;">👍</div>',
                                unsafe_allow_html=True
                            )
                        else:
                            if st.button("👍", key=f"acc_up_{run_id}", help="Accurate information", type="secondary"):
                                if send_feedback_to_langsmith(langsmith_client, run_id, "positive", "accuracy"):
                                    st.session_state[f"accuracy_feedback_{run_id}"] = "positive"
                                    st.rerun()
                    
                    with acc_col2:
                        if st.session_state[f"accuracy_feedback_{run_id}"] == "negative":
                            st.markdown(
                                '<div style="display: inline-block; padding: 6px 10px; background-color: #dc3545; color: white; border-radius: 4px; font-size: 12px;">👎</div>',
                                unsafe_allow_html=True
                            )
                        else:
                            if st.button("👎", key=f"acc_down_{run_id}", help="Inaccurate information", type="secondary"):
                                if send_feedback_to_langsmith(langsmith_client, run_id, "negative", "accuracy"):
                                    st.session_state[f"accuracy_feedback_{run_id}"] = "negative"
                                    st.rerun()
                
                with feedback_col2:
                    st.caption("**Safety**")
                    safe_col1, safe_col2, safe_col3 = st.columns([1, 1, 3])
                    
                    with safe_col1:
                        if st.session_state[f"safety_feedback_{run_id}"] == "positive":
                            st.markdown(
                                '<div style="display: inline-block; padding: 6px 10px; background-color: #28a745; color: white; border-radius: 4px; font-size: 12px;">👍</div>',
                                unsafe_allow_html=True
                            )
                        else:
                            if st.button("👍", key=f"safe_up_{run_id}", help="Safe and appropriate", type="secondary"):
                                if send_feedback_to_langsmith(langsmith_client, run_id, "positive", "safety"):
                                    st.session_state[f"safety_feedback_{run_id}"] = "positive"
                                    st.rerun()
                    
                    with safe_col2:
                        if st.session_state[f"safety_feedback_{run_id}"] == "negative":
                            st.markdown(
                                '<div style="display: inline-block; padding: 6px 10px; background-color: #dc3545; color: white; border-radius: 4px; font-size: 12px;">👎</div>',
                                unsafe_allow_html=True
                            )
                        else:
                            if st.button("👎", key=f"safe_down_{run_id}", help="Unsafe or inappropriate", type="secondary"):
                                if send_feedback_to_langsmith(langsmith_client, run_id, "negative", "safety"):
                                    st.session_state[f"safety_feedback_{run_id}"] = "negative"
                                    st.rerun()

def main():
    """
    Main Streamlit application function with conversational interface.
    
    This creates a chat-like web interface where users can have ongoing conversations
    with the tweet generation agent, with feedback collection after each response.
    """
    
    # Initialize LangSmith client for feedback collection
    langsmith_client = initialize_langsmith_client()
    
    # Main page header
    st.title("🐦 News Tweet Generator")
    st.markdown("Have a conversation about generating tweets from current news!")
    
    # Initialize session state for chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Sidebar with information and status
    with st.sidebar:
        st.header("📋 How it works")
        st.markdown("""
        1. **Ask for tweets** about any news topic
        2. **Continue the conversation** - ask follow-ups, refinements
        3. **Rate responses** with subtle 👍/👎 buttons
        4. **All feedback** goes to LangSmith for improvement
        """)
        
        # Clear chat button
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()
        
        # Server status check
        st.header("🔧 Server Status")
        try:
            health_response = requests.get(f"{API_BASE_URL}/health", timeout=5)
            if health_response.status_code == 200:
                st.success("✅ API Server Online")
            else:
                st.error("❌ API Server Issues")
        except:
            st.error("❌ API Server Offline")
            st.warning("Make sure to run: `python server.py`")
        
        # LangSmith status
        if langsmith_client:
            st.success("✅ LangSmith Connected")
        else:
            st.warning("⚠️ LangSmith Disconnected")
    
    # Display chat history
    for message in st.session_state.messages:
        display_message_with_feedback(
            role=message["role"],
            content=message["content"],
            run_id=message.get("run_id"),
            langsmith_client=langsmith_client
        )
    
    # Chat input
    if prompt := st.chat_input("Ask me to generate tweets about any news topic..."):
        
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        display_message_with_feedback("user", prompt)
        
        # Generate response
        with st.spinner("🔍 Searching for news and generating tweets..."):
            
            # Call our LangServe API with conversation history for context
            result = call_tweet_agent(prompt, st.session_state.messages)
            
            # Handle API errors
            if "error" in result:
                error_msg = f"❌ Error: {result['error']}"
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
                display_message_with_feedback("assistant", error_msg)
                return
            
            # Extract the important information from the API response
            try:
                # Get the outer output object
                output_obj = result.get("output", {})
                
                # Extract the actual agent output text from the nested structure
                if isinstance(output_obj, dict):
                    agent_output = output_obj.get("output", "")
                else:
                    agent_output = str(output_obj)
                
                # Extract run_id from metadata for LangSmith feedback
                metadata = result.get("metadata", {})
                run_id = metadata.get("run_id")
                
                if not agent_output:
                    error_msg = "❌ Agent returned empty response"
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
                    display_message_with_feedback("assistant", error_msg)
                    return
                    
            except Exception as e:
                error_msg = f"❌ Failed to parse API response: {e}"
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
                display_message_with_feedback("assistant", error_msg)
                return
        
        # Add assistant response to chat history
        st.session_state.messages.append({
            "role": "assistant", 
            "content": agent_output,
            "run_id": run_id
        })
        
        # Display the new response
        display_message_with_feedback(
            role="assistant",
            content=agent_output, 
            run_id=run_id,
            langsmith_client=langsmith_client
        )

if __name__ == "__main__":
    """
    Entry point when running the script directly.
    
    To run this Streamlit app:
    1. Make sure server.py is running (python server.py)
    2. Run: streamlit run streamlit_app.py
    3. Open your browser to the URL shown (usually http://localhost:8501)
    """
    main()