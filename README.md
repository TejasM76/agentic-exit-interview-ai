# Agentic AI Exit Interview System

An **agentic AI system** that conducts structured exit interviews: it asks 5–6 predefined questions, decides when to ask follow-ups based on response quality, and produces a structured summary of insights. Built with **LangGraph** and **LangChain** for a single, production-ready architecture used by both CLI and web UI.

---

## Why “Agentic”?

- **State-machine workflow** — A LangGraph state graph (`interview_node` → optional follow-up → next question → `summarize_node`) drives the conversation instead of a simple chat loop.
- **Autonomous decisions** — The LLM decides via structured output (Pydantic) whether an answer is sufficient or needs a follow-up, with a cap of one follow-up per question to keep interviews concise.
- **Context-aware** — Full conversation history is passed into each decision and into the final summarization step.
- **Structured outputs** — Transcript and summary are persisted in predictable formats (text + JSON) for downstream use.

---

## Features

| Feature | Description |
|--------|--------------|
| **Unified agent** | Same LangGraph agent powers the CLI (`main.py`), Streamlit app (`app.py`), and non-interactive demo (`demo_run.py`). |
| **Smart follow-ups** | LLM evaluates each response; inserts one follow-up when an answer is vague or needs clarification. |
| **Structured summary** | Pydantic-backed JSON: `top_reasons_for_exit`, `employee_sentiment`, `improvement_suggestions`, `manager_team_relationship`, `would_recommend`. |
| **LLM-agnostic** | Works with **Groq** (`llama-3.3-70b-versatile`) or **OpenAI** (`gpt-4o-mini`) via environment variables. |

---

## Quick Start

### 1. Setup

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and add GROQ_API_KEY=... or OPENAI_API_KEY=...
```

### 2. Run the interview

**CLI (terminal):**

```bash
python main.py
```

**Web UI (Streamlit):**

```bash
streamlit run app.py
```

**Non-interactive demo (scripted answers):**

```bash
python demo_run.py
```

---

## Project structure

```
agentic_ai_exit_interview_project/
├── agent.py          # LangGraph workflow (interview_node, summarize_node, routing)
├── config.py         # Single source of interview questions
├── models.py         # Pydantic models (ExitInterviewSummary, etc.)
├── storage.py        # Helpers to save transcript.txt and summary.json
├── main.py           # CLI entrypoint
├── app.py            # Streamlit UI (uses same agent)
├── demo_run.py       # Automated demo with scripted answers
├── requirements.txt  # Pinned dependencies
├── architecture.md   # Design and state-machine explanation
├── transcript.txt    # Sample/output conversation log
└── summary.json      # Sample/output structured summary
```

---

## Sample output

After an interview, the system produces:

- **`transcript.txt`** — Full conversation (Interviewer AI / Employee turns).
- **`summary.json`** — Structured insights, for example:

```json
{
  "top_reasons_for_exit": ["career growth", "lacking diverse experience with projects"],
  "employee_sentiment": "Positive",
  "improvement_suggestions": ["online learning hub", "diverse experience with projects"],
  "manager_team_relationship": "good",
  "would_recommend": true
}
```

See `architecture.md` for the state graph, node roles, and how follow-up vs. next-question decisions are made.

---

## Evaluation alignment

| Criterion | How it’s addressed |
|-----------|--------------------|
| Agentic design | LangGraph state graph; LLM-driven follow-up and summarization. |
| LLM integration | LangChain + structured outputs (Pydantic); Groq/OpenAI support. |
| Conversation flow | Sequential questions with optional follow-up; clear progression. |
| Data structuring | JSON summary schema; transcript in consistent text format. |
| Insight generation | Summary extracts reasons, sentiment, suggestions, recommendation. |
| Code quality | Single agent reused across CLI/Streamlit/demo; config and storage separated. |

---

## License

MIT.
