from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from pathlib import Path


MODEL_BY_PROVIDER = {
    "anthropic": "anthropic/claude-sonnet-4-20250514",
    "openai": "openai/gpt-4o-mini",
}


def resolve_llm_config(
    provider: str,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Return the selected CrewAI model and its API key."""
    provider = provider.strip().lower()
    if provider not in MODEL_BY_PROVIDER:
        raise ValueError("provider must be 'anthropic' or 'openai'")

    environment = os.environ if environ is None else environ
    key_name = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
    api_key = environment.get(key_name, "").strip()
    if not api_key:
        raise ValueError(f"{key_name} is required for the {provider} provider")

    return MODEL_BY_PROVIDER[provider], api_key


def build_research_crew(topic: str, provider: str):
    model, api_key = resolve_llm_config(provider)
    if not os.getenv("TAVILY_API_KEY", "").strip():
        raise ValueError("TAVILY_API_KEY is required for web search")

    from crewai import Agent, Crew, LLM, Process, Task
    from crewai_tools import TavilySearchTool

    llm = LLM(model=model, api_key=api_key, temperature=0.2)
    search = TavilySearchTool()

    researcher = Agent(
        role="Researcher",
        goal=(
            f"Research {topic!r} using multiple credible, independent web sources. "
            "Gather verifiable facts, contrasting perspectives, publication dates, "
            "and direct source URLs."
        ),
        backstory=(
            "You are a careful research librarian. You distinguish primary sources "
            "from commentary, verify claims across sources, and never invent a fact "
            "or a citation."
        ),
        tools=[search],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
    analyst = Agent(
        role="Analyst",
        goal=(
            "Find patterns, disagreements, evidence gaps, assumptions, and practical "
            "implications in the research. Keep claims tied to the supplied evidence."
        ),
        backstory=(
            "You are a balanced analyst who separates evidence from interpretation, "
            "tests competing explanations, and calls out uncertainty."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
    writer = Agent(
        role="Report Writer",
        goal=(
            "Write a concise, useful Markdown report on the requested topic with "
            "actionable takeaways and traceable citations."
        ),
        backstory=(
            "You turn complex research into clear prose without overstating "
            "certainty. You preserve source URLs and clearly label limitations."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    research_task = Task(
        description=(
            "Research the following topic: {topic}\n\n"
            "Search for at least five relevant results across multiple credible "
            "sources. Prefer original research, official data, and primary sources "
            "where available. Record each useful source's title, publisher, date "
            "when available, direct URL, and the specific claim it supports. Include "
            "contrasting perspectives and note any claims that could not be verified. "
            "Do not treat search snippets as sufficient evidence."
        ),
        expected_output=(
            "A structured research brief with sourced facts, perspectives, "
            "publication dates when available, direct URLs, and explicit evidence "
            "limitations."
        ),
        agent=researcher,
    )
    analysis_task = Task(
        description=(
            "Analyze the research brief for {topic}. Identify recurring patterns, "
            "meaningful conflicts between sources, evidence quality, important gaps, "
            "and practical opportunities or risks. Distinguish well-supported "
            "conclusions from tentative interpretations. Do not add uncited facts."
        ),
        expected_output=(
            "An evidence-grounded analysis organized into findings, conflicts, "
            "limitations, and implications, with references to the research brief's "
            "source URLs."
        ),
        agent=analyst,
        context=[research_task],
    )
    writing_task = Task(
        description=(
            "Write the final report about {topic} in Markdown using only the "
            "research and analysis provided. Include a short executive summary, key "
            "findings, conflicting evidence or open questions, actionable takeaways, "
            "and a numbered Sources list with direct URLs. Attach source links to "
            "the relevant claims. Never fabricate citations; state when evidence is "
            "limited or inconclusive."
        ),
        expected_output=(
            "A polished, concise Markdown report with an executive summary, "
            "evidence-grounded findings, caveats, actionable takeaways, and a "
            "numbered list of directly linked sources."
        ),
        agent=writer,
        context=[research_task, analysis_task],
    )

    return Crew(
        agents=[researcher, analyst, writer],
        tasks=[research_task, analysis_task, writing_task],
        process=Process.sequential,
        verbose=True,
    )


def run_research(topic: str, provider: str, output_path: Path) -> Path:
    from dotenv import load_dotenv

    topic = topic.strip()
    if not topic:
        raise ValueError("topic must not be empty")

    load_dotenv()
    result = build_research_crew(topic, provider).kickoff(inputs={"topic": topic})
    report = str(result).strip()
    if not report:
        raise RuntimeError("The research crew returned an empty report")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report + "\n", encoding="utf-8")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research a topic with a sequential multi-agent crew."
    )
    parser.add_argument("topic", nargs="+", help="Topic to research")
    parser.add_argument(
        "--provider",
        choices=sorted(MODEL_BY_PROVIDER),
        default=os.getenv("LLM_PROVIDER", "anthropic").lower(),
        help="LLM provider (default: LLM_PROVIDER or anthropic)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("report.md"),
        help="Markdown report path (default: report.md)",
    )
    return parser.parse_args()


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    args = parse_args()
    try:
        output_path = run_research(" ".join(args.topic), args.provider, args.output)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(f"Research report saved to {output_path}")


if __name__ == "__main__":
    main()
