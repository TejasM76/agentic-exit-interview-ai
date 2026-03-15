# Architecture Explanation: Agentic Exit Interview System

## Overview

This system is built using **LangGraph** and **LangChain** to orchestrate an AI agent that conducts a structured exit interview. The design is a **state-machine**: one compiled graph is used by the **CLI** (`main.py`), the **Streamlit app** (`app.py`), and the **demo script** (`demo_run.py`), so behavior and logic stay consistent everywhere.

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  interview  │────▶│ router (action) │────▶│ summarize_node  │──▶ END
│    _node    │     │ summarize / end │     │ → summary JSON  │
└──────┬──────┘     └────────────────┘     └─────────────────┘
       │
       │ (wait_for_user: CLI/UI collects input, then re-invoke with new message)
       ▼
   [HumanMessage]
```

## 1. Agent Design Approach
Instead of a simple "chat loop", the system uses a **State Graph** (`LangGraph`). 

### State Management (`AgentState`)
The agent maintains an explicit state dictionary that includes:
- `current_question_index`: Tracks which of the predefined questions is currently active.
- `questions`: The list of predefined questions.
- `messages`: The chronological list of `HumanMessage` and `AIMessage` objects representing the conversation.
- `next_action`: A routing variable instructing the graph on where to transition next.

### Nodes and Transitions
- **`interview_node`**: The core decision engine. It looks at the current question and the user's latest response.
  - It uses `LLM.with_structured_output` (Pydantic `ConversationDecision`) to evaluate the user's response.
  - If the LLM indicates a follow-up is needed (and we haven’t already used the cap of one per question), it returns a follow-up question and the graph waits for the user.
  - Otherwise it increments `current_question_index` and returns the next predefined question, or marks the interview complete and routes to `summarize_node`.
- **`summarize_node`**: Triggered only when all predefined questions are answered. It feeds the full transcript to the LLM and uses structured output (`ExitInterviewSummary`) to extract reliable JSON data.

## 2. LLM Integration
The system relies heavily on **Tool Calling / Structured Outputs**. 
By enforcing JSON schemas on the LLM via Pydantic models, we guarantee predictable behavior:
1. **Decision Making**: The LLM guarantees a boolean `needs_follow_up` and a specific reasoning string, avoiding parsable string matching errors common in older agent designs.
2. **Insight Generation**: The final summary is highly structured, reliably grouping "reasons for exit" into lists and classifying "sentiment".

## 3. Data Structuring

The user's raw responses are kept in LangChain `HumanMessage` / `AIMessage` format to supply context to the LLM. Final outputs are saved via `storage.py`:

- **`transcript.txt`** — Human-readable full conversation log.
- **`summary.json`** — Machine-readable summary (e.g. `top_reasons_for_exit`, `employee_sentiment`, `improvement_suggestions`, `manager_team_relationship`, `would_recommend`) for dashboards or analytics.
