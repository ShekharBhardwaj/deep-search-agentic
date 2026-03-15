import asyncio
import os
from typing import Dict, List

from agents import Agent, Runner, WebSearchTool, function_tool, gen_trace_id, trace
from agents.model_settings import ModelSettings
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# ------------------------------------------------------------
# 1) Environment setup
# ------------------------------------------------------------
# Reads OPENAI_API_KEY from .env into process environment variables.
load_dotenv(override=True)


# ------------------------------------------------------------
# 2) Structured output models (what each agent should return)
# ------------------------------------------------------------
class WebSearchTerm(BaseModel):
    reason: str = Field(description="Why this search helps answer the user query.")
    query: str = Field(description="The exact search query to run on the web.")


class WebSearchPlan(BaseModel):
    searches: List[WebSearchTerm] = Field(
        description="A short list of web searches to run."
    )


class ReportData(BaseModel):
    short_summary: str = Field(description="2-3 sentence summary of findings.")
    markdown_report: str = Field(description="Detailed report in markdown format.")
    follow_up_questions: List[str] = Field(
        description="Useful follow-up questions to research next."
    )


# ------------------------------------------------------------
# 3) Tool function: save report as local HTML file
# ------------------------------------------------------------
@function_tool
def save_report_html(subject: str, html_body: str) -> Dict[str, str]:
    """Save formatted report to a local HTML file."""
    output_file = "search_report.html"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html_body)
    return {
        "status": "success",
        "path": os.path.abspath(output_file),
        "subject": subject,
    }


# ------------------------------------------------------------
# 4) Agent definitions
# ------------------------------------------------------------
HOW_MANY_SEARCHES = 3

planner_agent = Agent(
    name="PlannerAgent",
    instructions=(
        f"You are a research planner. Given a user query, generate exactly "
        f"{HOW_MANY_SEARCHES} web searches that best answer it."
    ),
    model="gpt-4o-mini",
    output_type=WebSearchPlan,
)

search_agent = Agent(
    name="SearchAgent",
    instructions=(
        "You are a web research assistant. For each search term, summarize the "
        "most important findings in 2-3 short paragraphs under 300 words."
    ),
    tools=[WebSearchTool(search_context_size="low")],
    model="gpt-4o-mini",
    model_settings=ModelSettings(tool_choice="required"),
)

writer_agent = Agent(
    name="WriterAgent",
    instructions=(
        "You are a senior research writer. Use the provided query and search "
        "summaries to produce a clear, detailed markdown report."
    ),
    model="gpt-4o-mini",
    output_type=ReportData,
)

email_agent = Agent(
    name="EmailAgent",
    instructions=(
        "You receive a markdown report. Convert it into clean HTML and call the "
        "tool once with a useful subject and full HTML body."
    ),
    tools=[save_report_html],
    model="gpt-4o-mini",
    model_settings=ModelSettings(tool_choice="required"),
)


# ------------------------------------------------------------
# 5) Workflow functions
# ------------------------------------------------------------
async def plan_searches(query: str) -> WebSearchPlan:
    print("Step 1/4: Planning searches...")
    result = await Runner.run(planner_agent, f"User query: {query}")
    plan = result.final_output
    print(f"Planned {len(plan.searches)} searches.")
    return plan


async def search_one_item(item: WebSearchTerm) -> str:
    search_input = f"Search term: {item.query}\nReason: {item.reason}"
    result = await Runner.run(search_agent, search_input)
    return result.final_output


async def perform_searches(search_plan: WebSearchPlan) -> List[str]:
    print("Step 2/4: Running web searches...")
    tasks = [asyncio.create_task(search_one_item(item)) for item in search_plan.searches]
    search_results = await asyncio.gather(*tasks)
    print("Finished all searches.")
    return search_results


async def write_report(query: str, search_results: List[str]) -> ReportData:
    print("Step 3/4: Writing report...")
    writer_input = (
        f"Original user query: {query}\n\n"
        f"Summarized web findings:\n{chr(10).join(search_results)}"
    )
    result = await Runner.run(writer_agent, writer_input)
    print("Report created.")
    return result.final_output


async def export_report_as_html(report: ReportData) -> None:
    print("Step 4/4: Converting report to HTML file...")
    await Runner.run(email_agent, report.markdown_report)
    print("HTML saved to search_report.html")


async def run_research_workflow(query: str) -> ReportData:
    """Full end-to-end orchestration for one query."""
    search_plan = await plan_searches(query)
    search_results = await perform_searches(search_plan)
    report = await write_report(query, search_results)
    await export_report_as_html(report)
    return report


async def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")

    query = "Kids school fees are very high. How can parents reduce education costs?"
    trace_id = gen_trace_id()
    print(f"Starting workflow. trace_id={trace_id}")

    with trace("deep-search-agentic", trace_id=trace_id):
        report = await run_research_workflow(query)

    print("\n=== Short Summary ===")
    print(report.short_summary)
    print("\n=== Follow-up Questions ===")
    for index, question in enumerate(report.follow_up_questions, start=1):
        print(f"{index}. {question}")


if __name__ == "__main__":
    asyncio.run(main())
