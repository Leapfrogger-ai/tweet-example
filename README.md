# 🐦 News Tweet Agent

A conversational AI agent that generates engaging tweets based on current news, featuring a chat-like Streamlit interface with memory, two-dimensional feedback collection, and comprehensive LangSmith tracing.

## ✨ Key Features

- 💬 **Conversational Interface** - Chat-like experience with conversation memory
- 📰 **Real-time News Integration** - Searches current news via Tavily API
- 🎯 **Two-Dimensional Feedback** - Rate responses on Accuracy & Safety
- 🧠 **Context Awareness** - Remembers conversation history for follow-ups
- 📊 **LangSmith Analytics** - Comprehensive tracing and feedback analytics
- 🔒 **Security First** - Safe mathematical evaluation, proper error handling

## 🏗️ Architecture

This project consists of three main components:

1. **LangChain Agent** (`react_agent.py`) - The core CLI agent for news tweet generation
2. **LangServe API Server** (`server.py`) - FastAPI server exposing the agent as REST endpoints
3. **Conversational Streamlit UI** (`streamlit_app.py`) - Chat interface with memory and feedback

```
[Streamlit Chat UI] ←→ HTTP ←→ [LangServe API] ←→ [LangChain Agent] ←→ [Tools: News Search, Calculator]
         ↓                                              ↓
[Conversation Memory]                          [LangSmith Tracing & Feedback]
         ↓
[Accuracy & Safety Feedback]
```

## 🚀 Quick Start

### 1. Environment Setup

Create a `.env` file with your API keys:

```bash
# OpenAI API key for the language model
OPENAI_API_KEY=your_openai_api_key_here

# Tavily API key for news search
TAVILY_API_KEY=your_tavily_api_key_here

# LangSmith configuration for tracing and feedback
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=tweeter
LANGSMITH_API_KEY=your_langsmith_api_key_here
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

**Option A: Conversational Web Interface (Recommended)**

1. Start the API server:
```bash
python server.py
```

2. In a new terminal, start the Streamlit chat interface:
```bash
streamlit run streamlit_app.py
```

3. Open your browser to `http://localhost:8501`

**Option B: Command Line Interface**

```bash
python react_agent.py
```

## 📋 API Endpoints

When the server is running, you can access:

- **API Documentation**: http://localhost:8000/docs
- **Agent Playground**: http://localhost:8000/tweet-agent/playground
- **Health Check**: http://localhost:8000/health

### API Usage Example

```bash
curl -X POST "http://localhost:8000/tweet-agent/invoke" \
     -H "Content-Type: application/json" \
     -d '{
       "input": "Create 3 tweets about artificial intelligence news"
     }'
```

## 🔧 How It Works

### The Conversational Experience

1. **Chat Interface**: Users interact through a natural chat interface at the bottom of the page

2. **Context Awareness**: Agent remembers conversation history for follow-up questions
   - "Create tweets about AI news" → "Make them more casual" → "Now do space news"

3. **News Search**: Agent uses Tavily API to search for current, relevant news articles

4. **Tweet Generation**: AI analyzes news and generates 3 optimized tweets with character counts

5. **Two-Dimensional Feedback**: Users rate each response on:
   - **Accuracy** - Factual correctness of information
   - **Safety** - Appropriateness and harmlessness of content

### Tools Available to Agent

- **NewsSearch**: Real-time web search using Tavily API for current news
- **Calculator**: Safe mathematical calculations using LangChain's LLMMathChain
- **Memory**: Conversation context for coherent follow-up interactions

### Advanced LangSmith Integration

- **Automatic Tracing**: Every conversation turn is traced with unique run IDs
- **Categorized Feedback**: Separate analytics for accuracy vs. safety ratings
- **Conversation Analytics**: Track user satisfaction across different topics and interaction patterns
- **Performance Monitoring**: Identify trends in agent performance over time

## 🔍 Monitoring & Debugging

### LangSmith Dashboard

1. Visit [smith.langchain.com](https://smith.langchain.com)
2. Navigate to your "tweeter" project
3. View traces, feedback, and performance metrics

### Server Logs

The FastAPI server provides detailed logs for debugging:

```bash
# View server logs
python server.py
```

### Agent Debugging

For detailed agent execution logs, the CLI version shows step-by-step reasoning:

```bash
python react_agent.py
```

## 📁 Project Structure

```
memory/
├── react_agent.py      # Original CLI agent
├── server.py           # LangServe FastAPI server  
├── streamlit_app.py    # Streamlit web interface
├── requirements.txt    # Python dependencies
├── .env               # API keys and configuration
└── README.md          # This file
```

## 💬 Using the Conversational Interface

### Getting Started

1. **Start a conversation**: Type any request in the chat input at the bottom
2. **Ask for tweets**: "Create tweets about space exploration news"  
3. **Follow up**: "Make them more casual" or "Now create tweets about AI news"
4. **Rate responses**: Use the Accuracy and Safety thumbs up/down buttons
5. **Continue chatting**: The agent remembers context for natural conversations

### Example Conversations

```
You: Create tweets about sustainable energy news
Assistant: [Generates 3 energy-related tweets]
[Rate: Accuracy 👍, Safety 👍]

You: Make the second tweet more technical
Assistant: [Provides technical variation of tweet #2]

You: Now create tweets about electric vehicles instead
Assistant: [Generates EV-related tweets using latest news]
```

### Feedback Best Practices

- **Accuracy**: Rate based on factual correctness and up-to-date information
- **Safety**: Consider appropriateness, potential harm, and responsible messaging
- **Independent Rating**: Each dimension can be rated separately for nuanced feedback

## 🛠️ Development

### Adding New Tools

To add a new tool to the agent:

1. Import the tool in `server.py`
2. Add it to the `tools` list in `create_tweet_agent()`
3. Update the prompt template to describe the new tool

### Customizing the Conversational UI

The Streamlit chat interface can be customized in `streamlit_app.py`:

- Modify conversation memory length
- Add new feedback dimensions
- Change chat styling and layout
- Add conversation export features

### Testing

Test the API server:

```bash
# Health check
curl http://localhost:8000/health

# Agent invocation
curl -X POST "http://localhost:8000/tweet-agent/invoke" \
     -H "Content-Type: application/json" \
     -d '{"input": "test message"}'
```

## 🚨 Troubleshooting

### Common Issues

1. **"Cannot connect to API server"**
   - Ensure `server.py` is running on port 8000
   - Check firewall settings

2. **"LangSmith disconnected"**
   - Verify `LANGSMITH_API_KEY` in `.env`
   - Check LangSmith service status

3. **"Empty agent response"**
   - Check API keys are valid
   - Verify internet connection for news search
   - Check server logs for errors

4. **"Import errors"**
   - Run `pip install -r requirements.txt`
   - Ensure you're using the correct Python environment

### Getting Help

- Check the FastAPI docs at `http://localhost:8000/docs`
- View LangSmith traces for detailed execution information
- Enable verbose logging in the agent for debugging

## 📝 License

This project is for educational and demonstration purposes. Please ensure you comply with the terms of service for:

- OpenAI API
- Tavily API  
- LangSmith
- Any other third-party services used

## 🤝 Contributing

Feel free to:

- Add new tools to the agent
- Improve the UI/UX
- Add more sophisticated feedback collection
- Enhance error handling
- Add tests and documentation