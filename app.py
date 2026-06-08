import os
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine
from llama_index.core import SQLDatabase, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.core.indices.struct_store import NLSQLTableQueryEngine
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.query_engine import RouterQueryEngine, CustomQueryEngine
from llama_index.core.selectors import LLMSingleSelector

# =====================================================================
# STREAMLIT PAGE CONFIGURATION (Must be at the very top)
# =====================================================================
st.set_page_config(page_title="Data Insights AI", page_icon="📊", layout="wide")
st.title("📊 Sales Analytics AI Assistant")
st.markdown("Ask general questions about your sales data or explicitly ask for charts (e.g., *'Show me a bar chart of monthly revenue'*).")

# =====================================================================
# 1. INITIALIZE ENGINE (Cached so it only runs once)
# =====================================================================
@st.cache_resource
def initialize_analytics_engine():
    API_KEY = "XXXXXXXXX"  # 👈 REPLACE WITH YOUR ACTUAL GEMINI API KEY
    os.environ["GEMINI_API_KEY"] = API_KEY
    os.environ["GOOGLE_API_KEY"] = API_KEY

    Settings.llm = GoogleGenAI(model="models/gemini-2.5-flash", api_key=API_KEY)
    Settings.embed_model = GoogleGenAIEmbedding(model_name="models/text-embedding-004", api_key=API_KEY)

    db_path = Path("folder_path/sales.db").resolve()   #REPLACE WITH YOUR ACTUAL PATH
    db_engine = create_engine(f"sqlite:///{db_path}")

    sql_database = SQLDatabase(db_engine, include_tables=["monthly_sales"])

    sql_query_engine = NLSQLTableQueryEngine(
        sql_database=sql_database,
        llm=Settings.llm,
        verbose=False
    )

    # Internal helper function that returns the actual Plotly figure object 
    # instead of doing a blocking `fig.show()` pop-up window
    def get_chart_object(sql_query: str, chart_type: str, x_column: str, y_column: str, title: str):
        try:
            df = pd.read_sql_query(sql_query, db_engine)
            if df.empty: return None
            col_mapping = {col.lower(): col for col in df.columns}
            x_clean = col_mapping.get(x_column.lower(), x_column)
            y_clean = col_mapping.get(y_column.lower(), y_column)

            if x_clean not in df.columns or y_clean not in df.columns: return None

            if chart_type.lower() == 'line':
                fig = px.line(df, x=x_clean, y=y_clean, title=title, markers=True)
            else:
                fig = px.bar(df, x=x_clean, y=y_clean, title=title)
                
            fig.update_layout(template="plotly_dark", hovermode="x unified")
            return fig
        except:
            return None

    class DynamicChartGenerationEngine(CustomQueryEngine):
        llm: object
        def custom_query(self, query_str: str):
            schema_info = "Table 'monthly_sales' has columns: ['month', 'product_category', 'revenue', 'units_sold', 'profit_margin']"
            prompt = f"""
            You are an expert data analyst. Generate parameters for a Plotly chart.
            Database Schema: {schema_info}
            User Request: "{query_str}"
            Respond ONLY with a valid JSON object matching this structure:
            {{"sql_query": "SELECT...", "chart_type": "bar/line", "x_column": "...", "y_column": "...", "title": "..."}}
            """
            try:
                raw_llm_output = self.llm.complete(prompt).text.strip()
                if raw_llm_output.startswith("```json"):
                    raw_llm_output = raw_llm_output.split("```json")[1].split("```")[0].strip()
                elif raw_llm_output.startswith("```"):
                    raw_llm_output = raw_llm_output.split("```")[1].split("```")[0].strip()
                    
                params = json.loads(raw_llm_output)
                
                # Fetch the dynamic Plotly object
                fig = get_chart_object(
                    sql_query=params["sql_query"], chart_type=params["chart_type"],
                    x_column=params["x_column"], y_column=params["y_column"], title=params["title"]
                )
                
                if fig is not None:
                    return {"text": f"📊 Generated chart: {params['title']}", "fig": fig}
                return {"text": "Failed to extract matching data columns for chart.", "fig": None}
            except Exception as e:
                return {"text": f"Chart configuration error: {str(e)}", "fig": None}

    chart_engine = DynamicChartGenerationEngine(llm=Settings.llm)

    visualization_tool = QueryEngineTool(
        query_engine=chart_engine,
        metadata=ToolMetadata(name="chart_generator", description="Use ONLY when the user explicitly requests a chart, plot, graph, or trend visualization.")
    )

    sql_tool = QueryEngineTool(
        query_engine=sql_query_engine,
        metadata=ToolMetadata(name="sql_analytics_engine", description="Use for general textual questions, summaries, and calculations.")
    )

    router_agent = RouterQueryEngine(
        selector=LLMSingleSelector.from_defaults(llm=Settings.llm),
        query_engine_tools=[sql_tool, visualization_tool],
        verbose=False
    )
    return router_agent

# Initialize the router engine
agent = initialize_analytics_engine()

# =====================================================================
# 2. CHAT HISTORY MANAGEMENT (Streamlit Session State)
# =====================================================================
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am connected to your sales database. Ask me anything or request a visualization!", "fig": None}
    ]

# Render historical logs down the page
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["fig"] is not None:
            st.plotly_chart(message["fig"], use_container_width=True)

# =====================================================================
# 3. INTERACTIVE CHAT BOX INTERFACE
# =====================================================================
if user_question := st.chat_input("Ask a question about monthly sales..."):
    
    # 1. Show user message
    with st.chat_message("user"):
        st.write(user_question)
    st.session_state.messages.append({"role": "user", "content": user_question, "fig": None})

    # 2. Compute AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking and querying database..."):
            try:
                raw_response = agent.query(user_question)
                
                # Check if it returned a raw dictionary (from our Chart engine) 
                # or a standard LlamaIndex Response object (from the SQL text engine)
                if isinstance(raw_response.response, dict):
                    output_text = raw_response.response["text"]
                    output_fig = raw_response.response["fig"]
                else:
                    output_text = str(raw_response)
                    output_fig = None
                
                # Render content out to the web UI
                st.write(output_text)
                if output_fig is not None:
                    st.plotly_chart(output_fig, use_container_width=True)
                
                # Commit to persistent session log so it survives web re-renders
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": output_text, 
                    "fig": output_fig
                })
                
            except Exception as e:
                st.error(f"Operational Error: {str(e)}")