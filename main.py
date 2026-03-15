import os
import sys
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from agent import create_graph, AgentState
from storage import save_transcript, save_summary
from config import EXIT_INTERVIEW_QUESTIONS

load_dotenv()

def main():
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("GROQ_API_KEY"):
        print("Error: Please set OPENAI_API_KEY or GROQ_API_KEY in the .env file in this directory.")
        print("Example: GROQ_API_KEY=your_key")
        sys.exit(1)

    print("==========================================")
    print("      HR Agentic Exit Interview System    ")
    print("==========================================\n")
    
    employee_name = input("Please enter your name: ").strip()
    if not employee_name:
        employee_name = "Employee"
        
    print(f"\nWelcome {employee_name}. We will begin the exit interview shortly.")
    print("Type 'quit' or 'exit' at any time to abort the interview early.\n")
    print("-" * 40)
    
    app = create_graph()
    state = {
        "employee_name": employee_name,
        "current_question_index": 0,
        "questions": EXIT_INTERVIEW_QUESTIONS,
        "messages": [],
        "interview_completed": False,
        "summary": {},
        "next_action": "interview_node",
        "follow_up_count": 0
    }
    state = app.invoke(state)

    while not state.get("interview_completed"):
        last_message = state["messages"][-1]
        print(f"\nInterviewer AI: {last_message.content}")
        user_input = input("\nYou: ").strip()

        if user_input.lower() in ["quit", "exit"]:
            print("\nInterview aborted by user.")
            sys.exit(0)
        if not user_input:
            print("(Please provide an answer)")
            continue

        state["messages"].append(HumanMessage(content=user_input))
        try:
            state = app.invoke(state)
        except Exception as e:
            print(f"\nError communicating with the AI model: {e}")
            sys.exit(1)

    print("\n" + "=" * 40)
    print("        Interview Completed")
    print("==========================================")
    print("Generating comprehensive summary...\n")
    transcript_lines = []
    for msg in state["messages"]:
        role = "Interviewer AI" if msg.type == "ai" else "You"
        transcript_lines.append(f"{role}: {msg.content}")
        
    save_transcript(transcript_lines)
    print("-> Saved conversation transcript to transcript.txt")
    
    if state.get("summary"):
        save_summary(state["summary"])
        print("-> Saved structured summary to summary.json")
        
        print("\n--- Summary Insights ---")
        for k, v in state["summary"].items():
            key_formatted = k.replace('_', ' ').capitalize()
            if isinstance(v, list):
                print(f"{key_formatted}:")
                for item in v:
                    print(f"  - {item}")
            else:
                print(f"{key_formatted}: {v}")
    
    print("\nThank you for your feedback!")

if __name__ == "__main__":
    main()
