# ==================================================
# SECTION 1: Import libraries
# ==================================================
import os
import logging
from io import BytesIO
from pathlib import Path
from datetime import datetime, timedelta

import streamlit as st
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from crewai_tools import TXTSearchTool, TavilySearchTool
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

# ==================================================
# SECTION 2: Environment and file paths
# ==================================================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)
MODEL = os.getenv("MODEL", "openai/gpt-4o-mini")

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
KNOWLEDGE_FILE = BASE_DIR / "customer_support.txt"
ANSWERS_FILE = DATA_DIR / "answers.xlsx"
LOG_FILE = BASE_DIR / "support.log"
RETENTION_DAYS = 30
HEADERS = ("Timestamp", "Customer Query", "Internal Answer", "Web Search Answer")

# ==================================================
# SECTION 3: Streamlit page and logging
# ==================================================
st.set_page_config(page_title="ZenTech Customer Support", page_icon="💬", layout="wide")
st.title("💬 ZenTech Customer Support")
st.caption("Multi-Agent Customer Support | CrewAI + RAG")
logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# ==================================================
# SECTION 4: Validate required configuration
# ==================================================
for key in ("OPENAI_API_KEY", "TAVILY_API_KEY"):
    if not os.getenv(key):
        st.error(f"{key} is missing.")
        st.stop()

if not KNOWLEDGE_FILE.is_file():
    st.error("customer_support.txt is missing.")
    st.stop()

# ==================================================
# SECTION 5: Cache the internal RAG tool
# ==================================================
@st.cache_resource
def load_knowledge_tool(file_modified_time):
    """Reuse the RAG tool while the source file stays unchanged."""
    return TXTSearchTool(txt=str(KNOWLEDGE_FILE))

# ==================================================
# SECTION 6: Read Excel support records
# ==================================================
def read_support_records():
    """Read existing records without modifying the workbook."""
    if not ANSWERS_FILE.exists():
        return []

    workbook = load_workbook(ANSWERS_FILE, read_only=True)
    records = []
    try:
        sheet = workbook["Support History"]
        rows = sheet.iter_rows(values_only=True)
        if tuple(next(rows, ())) != HEADERS:
            raise ValueError("Unexpected Excel headers. Check answers.xlsx.")

        for row in rows:
            if all(value is None for value in row):
                continue
            timestamp, query, internal_answer, web_answer = row
            records.append({
                "timestamp": datetime.fromisoformat(str(timestamp)),
                "query": query or "",
                "internal_answer": internal_answer or "",
                "web_answer": web_answer or "",
            })
    finally:
        workbook.close()
    return records

# ==================================================
# SECTION 7: Keep records from the last 30 days
# ==================================================
def recent_records(records, now=None):
    cutoff = (now or datetime.now()) - timedelta(days=RETENTION_DAYS)
    return [record for record in records if record["timestamp"] >= cutoff]

# ==================================================
# SECTION 8: Build a readable Excel workbook
# ==================================================
def build_workbook(records):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Support History"
    sheet.append(HEADERS)

    # Format the headers and keep them visible while scrolling.
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="245B57")
    sheet.freeze_panes = "B2"
    for column, width in zip("ABCD", (24, 45, 75, 75)):
        sheet.column_dimensions[column].width = width

    # Store answers as literal text, not Excel formulas.
    for record in records:
        row_index = sheet.max_row + 1
        values = (
            record["timestamp"],
            record["query"],
            record["internal_answer"],
            record["web_answer"],
        )
        for column_index, value in enumerate(values, start=1):
            if isinstance(value, str) and len(value) > 32767:
                raise ValueError("An answer exceeds Excel's cell size limit.")
            cell = sheet.cell(row=row_index, column=column_index, value=value)
            if column_index == 1:
                cell.number_format = "yyyy-mm-dd hh:mm:ss"
            else:
                cell.data_type = "s"
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        sheet.row_dimensions[row_index].height = 90

    sheet.auto_filter.ref = sheet.dimensions
    return workbook

# ==================================================
# SECTION 9: Append a record and save the Excel file
# ==================================================
def save_support_record(query, internal_answer, web_answer):
    """Preserve previous records, prune expired ones, and append a new row."""
    now = datetime.now().replace(microsecond=0)
    records = recent_records(read_support_records(), now=now)
    records.append({
        "timestamp": now,
        "query": query,
        "internal_answer": internal_answer,
        "web_answer": web_answer,
    })

    # Save to a temporary workbook first, protecting the original on failure.
    workbook = build_workbook(records)
    temporary_file = ANSWERS_FILE.with_name("answers.tmp.xlsx")
    try:
        workbook.save(temporary_file)
        temporary_file.replace(ANSWERS_FILE)
    except PermissionError as error:
        raise RuntimeError("Close answers.xlsx in Excel and try again.") from error
    finally:
        workbook.close()
        if temporary_file.exists():
            temporary_file.unlink(missing_ok=True)

    logging.info("Excel record saved. Retained records: %s", len(records))
    return len(records)

# ==================================================
# SECTION 10: Define and execute the three-agent crew
# ==================================================
def run_support_crew(query):
    knowledge_tool = load_knowledge_tool(KNOWLEDGE_FILE.stat().st_mtime_ns)
    web_tool = TavilySearchTool()
    logging.info("Customer support workflow started")

    # Agent 1: Answer from the fictional company's internal knowledge.
    assistant = Agent(
        role="Assistant",
        goal="Answer customer queries using internal company knowledge.",
        backstory=(
            "You are a ZenTech customer support specialist. "
            "Use the internal knowledge retrieval tool. "
            "Never invent company policies or unsupported information."
        ),
        tools=[knowledge_tool],
        llm=MODEL,
        allow_delegation=False,
        verbose=True,
    )

    # Agent 2: Research general information using Tavily.
    web_assistant = Agent(
        role="Web Search Assistant",
        goal="Find relevant information from the internet.",
        backstory=(
            "You are a web research specialist. Provide answers with source URLs. "
            "ZenTech is a fictional company. Never treat generic web guidance "
            "as official ZenTech policy."
        ),
        tools=[web_tool],
        llm=MODEL,
        allow_delegation=False,
        verbose=True,
    )

    # Task 1: Retrieve the relevant internal policy.
    internal_task = Task(
        description=(
            "Answer the customer query: {query}. Use the internal knowledge "
            "retrieval tool. Answer only from retrieved information. "
            "If unavailable, say it is not in the internal knowledge base."
        ),
        expected_output="A clear answer grounded in the internal knowledge base.",
        agent=assistant,
    )

    # Task 2: Produce a separate web-based answer.
    web_task = Task(
        description=(
            "Search the internet for this customer query: {query}. "
            "Provide a separate answer based on search results, with source URLs. "
            "Do not present general information as ZenTech policy. "
            "Do not send confidential or personal information to the search tool."
        ),
        expected_output="An independent web-based answer with relevant source URLs.",
        agent=web_assistant,
    )

    # Custom tool: The Entry Agent triggers the save, but Python reads the
    # exact earlier task outputs. This avoids LLM copying errors and duplicates.
    save_state = {"saved": False, "count": 0}

    @tool("Save Customer Support Record To Excel")
    def save_to_excel(confirmation: str) -> str:
        """Save the current query and both completed answers. Pass 'save' to confirm."""
        if confirmation.strip().lower() != "save":
            return "Save not performed. Pass 'save' as confirmation."

        if save_state["saved"]:
            return "Already saved for this request. No duplicate row created."

        if internal_task.output is None or web_task.output is None:
            return "Cannot save: both previous task outputs are required."

        count = save_support_record(
            query,
            internal_task.output.raw,
            web_task.output.raw,
        )
        save_state.update(saved=True, count=count)
        return f"Saved successfully to answers.xlsx. Retained records: {count}."

    # Agent 3: Trigger the custom Excel tool.
    entry_agent = Agent(
        role="Entry Agent",
        goal="Save customer queries and both answers in Excel.",
        backstory=(
            "You maintain customer support records with 30-day retention. "
            "Use the custom Excel tool to save the current support record. "
            "Report the actual tool execution status without modifying the answers."
        ),
        tools=[save_to_excel],
        llm=MODEL,
        allow_delegation=False,
        verbose=True,
    )

    # Task 3: Both prior task outputs are explicitly provided as context.
    entry_task = Task(
        description=(
            "Save the current customer query {query} and both prior answers. "
            "Call the Save Customer Support Record To Excel tool with "
            "confirmation='save'. The tool captures the exact previous task outputs. "
            "Return both answers and the actual save status."
        ),
        expected_output="Both complete answers and the actual Excel save status.",
        agent=entry_agent,
        context=[internal_task, web_task],
    )

    # Execute the three assigned tasks in sequence.
    crew = Crew(
        agents=[assistant, web_assistant, entry_agent],
        tasks=[internal_task, web_task, entry_task],
        process=Process.sequential,
        verbose=True,
    )
    result = crew.kickoff(inputs={"query": query})

    # Capture exact answers for the UI and independently verify the saved row.
    internal_answer = internal_task.output.raw
    web_answer = web_task.output.raw
    saved = False
    if save_state["saved"]:
        records = read_support_records()
        saved = bool(
            records
            and records[-1]["query"] == query
            and records[-1]["internal_answer"] == internal_answer
            and records[-1]["web_answer"] == web_answer
        )

    logging.info("Workflow completed. Excel record verified: %s", saved)
    return internal_answer, web_answer, result.raw, saved

# ==================================================
# SECTION 11: Streamlit input and session state
# ==================================================
if "support_result" not in st.session_state:
    st.session_state.support_result = None

query = st.text_area(
    "Enter your customer support query",
    placeholder="Example: What is the refund policy?",
    height=100,
)
st.caption("Demo only: Do not enter passwords, personal or confidential information.")

# ==================================================
# SECTION 12: Run the crew once per submission
# ==================================================
if st.button("Submit Query", type="primary"):
    if not query.strip():
        st.warning("Please enter a query.")
    else:
        st.session_state.support_result = None
        try:
            with st.spinner("Three agents are processing your query..."):
                st.session_state.support_result = run_support_crew(query.strip())
        except Exception as error:
            logging.exception("Workflow execution failed")
            st.error(f"Execution failed: {error}")

# ==================================================
# SECTION 13: Display both agent responses
# ==================================================
if st.session_state.support_result is not None:
    internal_answer, web_answer, entry_result, saved = st.session_state.support_result
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📚 Internal Knowledge Answer")
        st.markdown(internal_answer)
    with col2:
        st.subheader("🌐 Web Search Answer")
        st.markdown(web_answer)

    with st.expander("Entry Agent Output"):
        st.write(entry_result)

    if saved:
        st.success("Both answers verified in data/answers.xlsx.")
    else:
        st.warning("Excel save could not be verified. Check Entry Agent Output and support.log.")

# ==================================================
# SECTION 14: Show and download the last 30 days
# ==================================================
st.divider()
st.subheader("Customer Support History")

try:
    records = recent_records(read_support_records())
    st.metric("Queries in the Last 30 Days", len(records))

    with st.expander("View Support History"):
        if not records:
            st.info("No support records available.")
        for record in reversed(records):
            st.caption(record["timestamp"].strftime("%Y-%m-%d %H:%M:%S"))
            st.markdown("**Customer Query**")
            st.write(record["query"])
            st.markdown("**Internal Answer**")
            st.write(record["internal_answer"])
            st.markdown("**Web Search Answer**")
            st.write(record["web_answer"])
            st.divider()

    # Export only non-expired records, even if no new query was submitted.
    if records:
        buffer = BytesIO()
        workbook = build_workbook(records)
        workbook.save(buffer)
        workbook.close()
        st.download_button(
            "Download 30-Day Support History (Excel)",
            data=buffer.getvalue(),
            file_name="answers.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
except Exception as error:
    logging.exception("Unable to load support history")
    st.error(f"Unable to load support history: {error}")

# ==================================================
# SECTION 15: Application footer
# ==================================================
st.divider()
st.caption("Gen AI Architect Program | Weekly Buildathon | CrewAI + Streamlit + RAG")
