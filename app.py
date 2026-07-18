#### stock analysis using crew and groq

import os
import streamlit as st
from crewai import Agent, Task, Crew, LLM
from crewai.tools import BaseTool
from serpapi import GoogleSearch
import yfinance as yf
from typing import Type
from pydantic import BaseModel, Field
import warnings


warnings.filterwarnings('ignore')

## UI

st.set_page_config(
    page_title="Stock Analysis using AI",
    layout="wide"
)

st.title("AI Stock Analysis System")
st.markdown("Multi Agent AI system powered by Crew and Groq")

### sidebar for API keys

with st.sidebar:
    st.header("API Configuration")

    groq_key = st.text_input("Groq API Key", type="password")
    st.markdown("[get Groq Key](https://console.groq.com/keys)")

    ### google api key

    serpapi_key = st.text_input("SerpApi Key", type="password")
    st.markdown("[Get SerpApi key](https://serpapi.com/dashboard)")

    st.markdown("----")
    st.info("Groq & SerpApi are free to use")

## check if keys are provided

if not groq_key or not serpapi_key:
    st.warning("Please enter your API keys")

    st.stop()


### set environment variables

os.environ["GROQ_API_KEY"] = groq_key
os.environ["SERPAPI_API_KEY"] = serpapi_key

## initialize LLM

@st.cache_resource
def get_llm(groq_key):
    return LLM(
        model="groq/llama-3.3-70b-versatile",
        api_key=groq_key,
        temperature=0.6
    )

llm = get_llm(groq_key)


### define tools

class StockSearchInput(BaseModel):
    query: str = Field(...,description="Search query")

class YahooFinanceInput(BaseModel):
    ticker: str = Field(..., description="Stock Ticker")

class StockSearchTool(BaseTool):
    name: str = "StockNewsSearcher"
    description: str = "Search for latest news using serpapi"
    args_schema: Type[BaseModel] = StockSearchInput

    def _run(self, query: str) -> str:
        """ Search for stock news using SerpAPI"""

        try:
            params = {
                "engine": "google",
                "q": query,
                "api_key": os.environ.get("SERPAPI_API_KEY"),
                "tbm": "nws",
                "num": 3
            }

            search = GoogleSearch(params)
            results = search.get_dict()

            news = results.get("news_results", results.get("organic_results", []))

            if not news:
                return "No recent news found"
            
            output = []

            for item in news[:3]:
                title = item.get("title", "")
                snippet = item.get("snippet", item.get("description", ""))
                output.append(f" {title}: {snippet[:100]}")
            return "\n".join(output)
        except Exception as e:
            return f"Error: {str(e)}"
        
    
class YahooFinanceTool(BaseTool):
    name: str = "YahooFinanceFetcher"
    description: str = "Get stock price data"
    args_schema: Type[BaseModel] = YahooFinanceInput

    def _run(self, ticker: str) -> str:
        """Fetch stock price data"""

        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="1mo")

            if hist.empty:
                return f"No data for {ticker}"
            
            latest = hist.tail(2)
            current = latest['Close'].iloc[-1]
            change = ((latest['Close'].iloc[-1] - latest['Close'].iloc[0]) / latest['Close'].iloc[0]) * 100

            return f""" Stock: {ticker}\nPrice: ${current:.2f}\nHigh: ${latest['High'].max():.2f}\nLow: ${latest['Low'].min():.2f}"""
        
        except Exception as e:
            return f"Error: {str(e)}"
        

## initialize tools

stock_search_tool = StockSearchTool()
yahoo_finance_tool = YahooFinanceTool()


#### create agents


@st.cache_resource
def get_agents(_llm):
    analyst = Agent(
        role='Stock Analyst',
        goal='Analyze Stocks',
        backstory='Financial Expert',
        verbose=False,
        llm=_llm,
        tools=[stock_search_tool, yahoo_finance_tool]
    )

    writer = Agent(
        role='Report Writer',
        goal='Write reports',
        backstory='Financial Writer',
        verbose=False,
        llm=_llm
    )

    return analyst, writer

analyst_agent, writer_agent = get_agents(llm)


### interface

col1, col2 = st.columns([2,1])

with col1:
    ticker = st.text_input("Enter stock ticker", value="AAPL", max_chars=10).upper()

with col2:
    analyze_btn = st.button("Analyze stock", type="primary", use_container_width=True)

if analyze_btn:
    if not ticker:
        st.error("Please enter a stock ticker")
    else:
        with st.spinner(f" Analyzing {ticker}...."):
            try:
                ### create task

                news_task = Task(
                    description=f"Search the latest news for {ticker} stock",
                    expected_output="News Summary",
                    agent=analyst_agent
                )

                price_task = Task(
                    description=f"Analyze {ticker} price trends",
                    expected_output="Price Analysis",
                    agent=analyst_agent
                )

                report_task = Task(
                    description=f""" Write investment report for {ticker},
                Include Summary, News, Price Analysis, Outlook. 
                Keep under 250 words.""",
                    expected_output="Investment report",
                    agent=writer_agent
                )

                ## calling crew

                crew = Crew(
                    agents=[analyst_agent, writer_agent],
                    tasks=[news_task, price_task, report_task],
                    verbose=False
                )

                result = crew.kickoff()

                result_text = str(result).replace('$', r'\$')

                ## display result

                st.success("Analysis completed")

                st.markdown("----")
                st.markdown(f"Investment Report - {ticker}")
                st.markdown(result_text)
                st.markdown("-----")

                ### download button

                st.download_button(
                    label="Download Report",
                    file_name=f"{ticker}_analysis.txt",
                    data=str(result_text),
                    mime="text/plain"
                )
            except Exception as e:
                st.error(f"Error: {str(e)}")

st.markdown("-----")
st.markdown("Powered by CrewAI and Groq")


