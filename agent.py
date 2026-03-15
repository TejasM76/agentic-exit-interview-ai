import os
from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from models import ExitInterviewSummary
from pydantic import BaseModel, Field
import operator

class AgentState(TypedDict):
    employee_name: str
    current_question_index: int
    questions: List[str]
    messages: Annotated[List[SystemMessage | HumanMessage | AIMessage], operator.add]
    interview_completed: bool
    summary: dict
    next_action: str
    follow_up_count: int


def get_llm():
    if os.getenv("GROQ_API_KEY"):
        return ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.7)
    elif os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)
    else:
        raise ValueError("Neither GROQ_API_KEY nor OPENAI_API_KEY is set in the environment.")

class ConversationDecision(BaseModel):
    reasoning: str = Field(description="Brief reasoning for the decision.")
    needs_follow_up: str = Field(description="'true' if answer is vague or needs clarification, 'false' otherwise.")
    follow_up_question: str = Field(description="Follow-up question when needs_follow_up is 'true'. Empty otherwise.")

    def should_follow_up(self) -> bool:
        return self.needs_follow_up.strip().lower() in ('true', '1', 'yes')

def interview_node(state: AgentState):
    llm = get_llm()
    index = state["current_question_index"]
    questions = state["questions"]
    messages = state.get("messages", [])
    follow_up_count = state.get("follow_up_count", 0)

    if not messages:
        first_q = questions[index]
        return {"messages": [AIMessage(content=first_q)], "next_action": "wait_for_user", "follow_up_count": 0}

    last_message = messages[-1]
    if isinstance(last_message, HumanMessage):
        current_q = questions[index]
        conversation_context = ""
        for msg in messages:
            role = "Interviewer" if isinstance(msg, AIMessage) else "Employee"
            conversation_context += f"{role}: {msg.content}\n"
            
        decision_prompt = f"""
        You are an experienced HR Exit Interviewer. 
        Your current main topic is: "{current_q}"
        
        Recent Conversation Context:
        {conversation_context}
        
        Focus on the Employee's latest response: "{last_message.content}"
        
        Evaluate this response. If it is too brief, vague, or mentions something that requires clarification, you should ask ONE relevant follow-up question.
        If the response is sufficiently detailed and clear to understand their feedback regarding the main topic, move on without a follow-up. Do not ask more than 1-2 follow-ups per main question to keep the interview short.
        """
        
        try:
            structured_llm = llm.with_structured_output(ConversationDecision)
            decision = structured_llm.invoke([SystemMessage(content=decision_prompt)])
        except Exception as e:
            print(f"Warning: LLM decision failed: {e}")
             decision = ConversationDecision(reasoning="Error", needs_follow_up="false", follow_up_question="")

        if decision.should_follow_up() and decision.follow_up_question and follow_up_count < 1:
            return {
                "messages": [AIMessage(content=decision.follow_up_question)], 
                "next_action": "wait_for_user",
                "follow_up_count": follow_up_count + 1
            }
        else:
            new_index = index + 1
            if new_index < len(questions):
                next_q = questions[new_index]
                return {
                    "current_question_index": new_index, 
                    "messages": [AIMessage(content=next_q)], 
                    "next_action": "wait_for_user",
                    "follow_up_count": 0
                }
            else:
                return {
                    "current_question_index": new_index,
                    "interview_completed": True,
                    "next_action": "summarize"
                }
                
    return {}


def summarize_node(state: AgentState):
    llm = get_llm()
    messages = state["messages"]
    transcript = ""
    for msg in messages:
        role = "Interviewer" if isinstance(msg, AIMessage) else "Employee"
        transcript += f"{role}: {msg.content}\n"
        
    prompt = f"""
    Based on the following exit interview transcript, generate a structured summary of the employee's feedback.
    Be objective and extract the key points clearly.
    
    Transcript:
    {transcript}
    """
    
    structured_llm = llm.with_structured_output(ExitInterviewSummary)
    summary_obj = structured_llm.invoke([SystemMessage(content=prompt)])
    
    return {"summary": summary_obj.model_dump(), "next_action": "end"}

def router(state: AgentState):
    action = state.get("next_action")
    if action == "summarize":
        return "summarize_node"
    elif action == "end":
        return END
    return "wait_for_user"

def create_graph():
    workflow = StateGraph(AgentState)
    
    workflow.add_node("interview_node", interview_node)
    workflow.add_node("summarize_node", summarize_node)
    
    workflow.set_entry_point("interview_node")
    workflow.add_conditional_edges("interview_node", router)
    workflow.add_edge("summarize_node", END)
    app = workflow.compile()
    return app
