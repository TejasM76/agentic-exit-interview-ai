"""
Streamlit UI for the Agentic Exit Interview system.
Uses the same LangGraph agent as main.py — single source of truth for all logic.
"""
import streamlit as st
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

from agent import create_graph
from config import EXIT_INTERVIEW_QUESTIONS
from storage import save_transcript, save_summary

load_dotenv()

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Exit Interview System",
    page_icon="🤝",
    layout="centered",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

.main-header {
    background: linear-gradient(135deg, rgba(102,126,234,0.15), rgba(118,75,162,0.15));
    border: 1px solid rgba(102,126,234,0.3);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    text-align: center;
    backdrop-filter: blur(10px);
}
.main-header h1 { color: #fff; font-weight: 700; margin: 0; font-size: 2rem; }
.main-header p  { color: rgba(255,255,255,0.65); margin: 0.5rem 0 0; font-size: 0.95rem; }

.chat-bubble-ai {
    background: linear-gradient(135deg, rgba(102,126,234,0.2), rgba(118,75,162,0.2));
    border: 1px solid rgba(102,126,234,0.35);
    border-radius: 18px 18px 18px 4px;
    padding: 1rem 1.4rem;
    margin: 0.6rem 0 0.6rem 0;
    color: #e2e8f0;
    max-width: 85%;
    font-size: 0.97rem;
    line-height: 1.6;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}
.chat-bubble-user {
    background: linear-gradient(135deg, rgba(79,172,254,0.2), rgba(0,242,254,0.1));
    border: 1px solid rgba(79,172,254,0.3);
    border-radius: 18px 18px 4px 18px;
    padding: 1rem 1.4rem;
    margin: 0.6rem 0 0.6rem auto;
    color: #e2e8f0;
    max-width: 85%;
    font-size: 0.97rem;
    line-height: 1.6;
    text-align: right;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}
.bubble-label-ai   { color: rgba(102,126,234,0.9); font-size: 0.75rem; font-weight: 600; margin-bottom: 0.3rem; letter-spacing: 0.05em; }
.bubble-label-user { color: rgba(79,172,254,0.9);  font-size: 0.75rem; font-weight: 600; margin-bottom: 0.3rem; text-align: right; letter-spacing: 0.05em; }

.summary-card {
    background: linear-gradient(135deg, rgba(16,185,129,0.1), rgba(5,150,105,0.1));
    border: 1px solid rgba(16,185,129,0.3);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-top: 1.5rem;
    color: #e2e8f0;
}
.summary-card h3 { color: #34d399; font-weight: 600; margin-top: 0; }
.summary-pill {
    display: inline-block;
    background: rgba(16,185,129,0.2);
    border: 1px solid rgba(16,185,129,0.4);
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-size: 0.82rem;
    margin: 0.2rem 0.2rem 0.2rem 0;
    color: #a7f3d0;
}
.sentiment-badge {
    display: inline-block;
    border-radius: 12px;
    padding: 0.4rem 1rem;
    font-weight: 600;
    font-size: 0.9rem;
}
.sentiment-positive { background: rgba(16,185,129,0.25); color: #34d399; border: 1px solid #34d399; }
.sentiment-neutral  { background: rgba(251,191, 36,0.25); color: #fbbf24; border: 1px solid #fbbf24; }
.sentiment-negative { background: rgba(239, 68, 68,0.25); color: #f87171; border: 1px solid #f87171; }

div[data-testid="stTextInput"] input {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 12px !important;
    color: #fff !important;
    font-size: 0.97rem !important;
    padding: 0.75rem 1rem !important;
}
div[data-testid="stButton"] button {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.6rem 2rem !important;
}
.progress-bar-container {
    background: rgba(255,255,255,0.08);
    border-radius: 10px;
    height: 6px;
    margin: 1rem 0;
    overflow: hidden;
}
.progress-bar-fill {
    height: 100%;
    border-radius: 10px;
    background: linear-gradient(90deg, #667eea, #764ba2);
    transition: width 0.5s ease;
}
.stApp, [data-testid="stAppViewContainer"] { opacity: 1 !important; }
</style>
""", unsafe_allow_html=True)

# ─── Session state ────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "started": False,
        "employee_name": "",
        "graph_state": None,           # Full LangGraph AgentState dict
        "greeting": "",                # Welcome message rendered before graph messages
        "completed": False,
        "summary_data": None,          # summary dict (plain dict) for display
        "pending_ai_response": False,  # Two-phase rendering: True while AI is thinking
        "last_user_answer": "",        # Holds the answer the AI needs to process
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─── Helpers ──────────────────────────────────────────────────────────────────
def render_chat():
    """Renders all messages from the LangGraph agent state as styled chat bubbles."""
    name = st.session_state["employee_name"]

    # Greeting bubble — pre-interview, not stored in agent state
    if st.session_state.get("greeting"):
        st.markdown(
            '<div class="bubble-label-ai">HR Interviewer AI</div>'
            f'<div class="chat-bubble-ai">{st.session_state["greeting"]}</div>',
            unsafe_allow_html=True,
        )

    gs = st.session_state.get("graph_state")
    if not gs:
        return

    for msg in gs.get("messages", []):
        if isinstance(msg, AIMessage):
            st.markdown(
                '<div class="bubble-label-ai">HR Interviewer AI</div>'
                f'<div class="chat-bubble-ai">{msg.content}</div>',
                unsafe_allow_html=True,
            )
        elif isinstance(msg, HumanMessage):
            st.markdown(
                f'<div class="bubble-label-user">{name}</div>'
                f'<div class="chat-bubble-user">{msg.content}</div>',
                unsafe_allow_html=True,
            )


def invoke_agent(user_input: str = None):
    """
    Runs the LangGraph agent (same graph used by main.py).
    If user_input is provided it is appended as a HumanMessage before invoking,
    which allows the agent to decide on follow-up or advance to the next question.
    """
    app = create_graph()
    state = st.session_state["graph_state"]
    if user_input:
        # Build a new list so we don't mutate the stored state in-place
        state["messages"] = state["messages"] + [HumanMessage(content=user_input)]
    new_state = app.invoke(state)
    st.session_state["graph_state"] = new_state
    return new_state


def save_outputs(state: dict):
    """Persists transcript.txt and summary.json using the shared storage helpers."""
    transcript_lines = [
        f"{'Interviewer AI' if isinstance(msg, AIMessage) else 'Employee'}: {msg.content}"
        for msg in state["messages"]
    ]
    save_transcript(transcript_lines)
    if state.get("summary"):
        save_summary(state["summary"])


# ─── Page header ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🤝 HR Exit Interview System</h1>
    <p>Powered by Agentic AI — LangGraph + LangChain + Groq / OpenAI</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Screen 1 — Name entry
# ═══════════════════════════════════════════════════════════════════════════════
if not st.session_state["started"]:
    st.markdown("#### Welcome! Please enter your name to begin the exit interview.")
    name_input = st.text_input("Your Name", placeholder="", key="name_field")

    if st.button("Start Interview"):
        if name_input.strip():
            name = name_input.strip()
            st.session_state["employee_name"] = name
            st.session_state["greeting"] = (
                f"Hi {name}, thank you for taking the time for this exit interview. "
                "Your honest feedback is valuable and helps us improve. Let's begin."
            )
            # Initialise and invoke the graph to get the very first question
            app = create_graph()
            initial_state = {
                "employee_name": name,
                "current_question_index": 0,
                "questions": EXIT_INTERVIEW_QUESTIONS,
                "messages": [],
                "interview_completed": False,
                "summary": {},
                "next_action": "interview_node",
                "follow_up_count": 0,
            }
            st.session_state["graph_state"] = app.invoke(initial_state)
            st.session_state["started"] = True
            st.rerun()
        else:
            st.warning("Please enter your name to continue.")

# ═══════════════════════════════════════════════════════════════════════════════
# Screen 2 — Interview in progress
# ═══════════════════════════════════════════════════════════════════════════════
elif not st.session_state["completed"]:
    gs    = st.session_state["graph_state"]
    total = len(EXIT_INTERVIEW_QUESTIONS)
    done  = min(gs["current_question_index"], total)
    pct   = int((done / total) * 100)

    st.markdown(f"""
    <div style="display:flex;justify-content:space-between;color:rgba(255,255,255,0.55);font-size:0.8rem;margin-bottom:4px;">
        <span>Question {min(done + 1, total)} of {total}</span>
        <span>{pct}% complete</span>
    </div>
    <div class="progress-bar-container">
        <div class="progress-bar-fill" style="width:{pct}%;"></div>
    </div>
    """, unsafe_allow_html=True)

    # Render existing conversation
    render_chat()

    # ── Phase 2: "thinking" bubble appears in chat, then the LLM is called ───
    if st.session_state.get("pending_ai_response"):
        st.markdown(
            '<div class="bubble-label-ai">HR Interviewer AI</div>'
            '<div class="chat-bubble-ai" style="opacity:0.65;">'
            '<em>⏳ HR Interviewer AI is thinking…</em>'
            '</div>',
            unsafe_allow_html=True,
        )
        new_state = invoke_agent(st.session_state["last_user_answer"])
        st.session_state["pending_ai_response"] = False
        st.session_state["last_user_answer"] = ""

        if new_state.get("interview_completed"):
            st.session_state["completed"] = True
            st.session_state["summary_data"] = new_state.get("summary")
            save_outputs(new_state)

        st.rerun()

    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)

    with st.form(key=f"chat_form_{len(gs['messages'])}", clear_on_submit=True):
        user_answer = st.text_input(
            "Your answer",
            placeholder="Enter to send message",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Send")

    # ── Phase 1: user submits → their bubble paints immediately ──────────────
    if submitted:
        if user_answer.strip():
            # Append to graph state so the bubble is visible on the very next render
            gs["messages"] = gs["messages"] + [HumanMessage(content=user_answer.strip())]
            st.session_state["graph_state"] = gs
            st.session_state["pending_ai_response"] = True
            st.session_state["last_user_answer"] = user_answer.strip()
            st.rerun()   # instant rerun → user bubble paints, Phase 2 fires next
        else:
            st.warning("Please type an answer before sending.")

# ═══════════════════════════════════════════════════════════════════════════════
# Screen 3 — Interview complete: summary display
# ═══════════════════════════════════════════════════════════════════════════════
else:
    render_chat()
    st.markdown("<div style='margin-top:2rem;'></div>", unsafe_allow_html=True)
    st.markdown("---")

    # summary_data is a plain dict (agent stores it via ExitInterviewSummary.model_dump())
    data = st.session_state.get("summary_data") or {}

    if data:
        sentiment = data.get("employee_sentiment", "Neutral")
        badge_cls = (
            "sentiment-positive" if "pos" in sentiment.lower()
            else "sentiment-negative" if "neg" in sentiment.lower()
            else "sentiment-neutral"
        )

        st.markdown("""
        <div class="summary-card">
            <h3>✅ Interview Complete — AI-Generated Summary</h3>
            <p style="color:rgba(255,255,255,0.6);">Results saved to transcript.txt and summary.json.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<p style="color:rgba(255,255,255,0.55);font-size:0.8rem;font-weight:600;margin-top:1.2rem;">OVERALL SENTIMENT</p>', unsafe_allow_html=True)
        st.markdown(f'<span class="sentiment-badge {badge_cls}">{sentiment}</span>', unsafe_allow_html=True)

        st.markdown('<p style="color:rgba(255,255,255,0.55);font-size:0.8rem;font-weight:600;margin-top:1rem;">PRIMARY REASONS FOR EXIT</p>', unsafe_allow_html=True)
        pills_html = "".join(f'<span class="summary-pill">{r}</span>' for r in data.get("top_reasons_for_exit", []))
        st.markdown(pills_html or "<p style='color:#e2e8f0;'>—</p>", unsafe_allow_html=True)

        st.markdown('<p style="color:rgba(255,255,255,0.55);font-size:0.8rem;font-weight:600;margin-top:1rem;">IMPROVEMENT SUGGESTIONS</p>', unsafe_allow_html=True)
        sugg_html = "".join(f'<span class="summary-pill">{s}</span>' for s in data.get("improvement_suggestions", []))
        st.markdown(sugg_html or "<p style='color:#e2e8f0;'>—</p>", unsafe_allow_html=True)

        st.markdown('<p style="color:rgba(255,255,255,0.55);font-size:0.8rem;font-weight:600;margin-top:1rem;">MANAGER / TEAM RELATIONSHIP</p>', unsafe_allow_html=True)
        st.markdown(f'<p style="color:#e2e8f0;">{data.get("manager_team_relationship", "—")}</p>', unsafe_allow_html=True)

        rec_label = "✅ Yes" if data.get("would_recommend") else "❌ No"
        st.markdown('<p style="color:rgba(255,255,255,0.55);font-size:0.8rem;font-weight:600;margin-top:1rem;">WOULD RECOMMEND</p>', unsafe_allow_html=True)
        st.markdown(f'<p style="color:#e2e8f0;">{rec_label}</p>', unsafe_allow_html=True)

        with st.expander("View raw summary.json"):
            st.json(data)

    if st.button("Start New Interview"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()