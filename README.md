# Multi-Agent Research Crew

Research a topic with three specialized AI agents: a web researcher, an
evidence-focused analyst, and a report writer. The agents run sequentially and
save a cited Markdown report to `report.md`.

## Requirements

- Python 3.10 or newer
- A Tavily API key for web search
- Either an Anthropic API key or an OpenAI API key

The researcher sends web searches to Tavily. CrewAI sends prompts and research
results to the selected language-model provider. Do not include secrets in
topics, reports, or commits. `.env` and the generated `report.md` are ignored by
Git.

## Setup

Create and activate a virtual environment, then install the dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `TAVILY_API_KEY` plus the key for your chosen provider.
`LLM_PROVIDER` defaults to `anthropic`; set it to `openai` to use OpenAI instead.
Alternatively, choose the provider on the command line.

## Run a research crew

```bash
python main.py "How are cities adapting to extreme heat?"
```

Choose OpenAI, or a different report location:

```bash
python main.py "Recent advances in battery recycling" --provider openai
python main.py "Urban heat adaptation" --output reports/urban-heat.md
```

The crew searches for multiple sources, analyzes patterns and disagreements,
then writes an executive summary, findings, limitations, takeaways, and a
numbered source list. Search and model results should be independently checked
before relying on them.

## Tests

Run the API-key selection and provider validation tests without making API calls:

```bash
python -m unittest discover -s tests
```

Application code is in `src/research_crew/`; run it from the project root with
`python main.py "<topic>"`.