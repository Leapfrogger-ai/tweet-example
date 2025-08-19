import os  # Standard library for accessing environment variables
import sys  # System-specific parameters and functions
from dotenv import load_dotenv  # Loads API keys from .env file
from langchain.agents import create_react_agent, AgentExecutor  # create_react_agent: Creates ReAct (Reasoning + Acting) agent; AgentExecutor: Executes agent and manages tool calls
from langchain.prompts import PromptTemplate  # Creates structured prompts with placeholders
from langchain.tools import Tool  # Wrapper to convert functions into agent-usable tools
from langchain_openai import ChatOpenAI  # Interface to OpenAI's GPT models
from langchain_community.tools.tavily_search import TavilySearchResults  # Real-time web search tool using Tavily's search API
from langchain.chains import LLMMathChain  # Built-in calculator tool

load_dotenv()  # Load API keys from .env file

# Initialize Tavily search tool
tavily_search = TavilySearchResults(max_results=3)

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# Initialize built-in calculator
llm_math = LLMMathChain.from_llm(llm=llm)

tools = [
    Tool(
        name="NewsSearch",
        func=tavily_search.run,
        description="Use this tool to search for current news and information on any topic. Input should be a news search query."
    ),
    Tool(
        name="Calculator",
        func=llm_math.run,
        description="Use this tool to perform mathematical calculations. Input should be a mathematical expression."
    )
]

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

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["input", "agent_scratchpad"],
    partial_variables={
        "tools": "\n".join([f"{tool.name}: {tool.description}" for tool in tools]),
        "tool_names": ", ".join([tool.name for tool in tools])
    }
)

llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

def main():
    # Check if running in interactive mode
    if not sys.stdin.isatty():
        print("❌ Error: This program requires an interactive terminal.")
        print("Please run it in a terminal with proper input capabilities.")
        return
    
    print("🐦 News Tweet Agent initialized!")
    print("I can create 3 engaging tweets based on current news for any topic you request.")
    print("Type 'quit' to exit.\n")
    
    while True:
        try:
            user_input = input("What news topic would you like tweets about? ")
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye! 👋")
                break
            
            if not user_input.strip():
                print("Please enter a topic!\n")
                continue
                
            print(f"\n🔍 Searching for {user_input} news and creating tweets...\n")
            response = agent_executor.invoke({"input": f"Create 3 tweets about {user_input} news"})
            print(f"\n📱 Your tweets:\n{response['output']}\n")
            print("-" * 50)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except EOFError:
            print("\n\nInput stream closed. Goodbye! 👋")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}\n")

if __name__ == "__main__":
    main()