from pydantic import BaseModel, Field
from typing import List

class InterviewState(BaseModel):
    employee_name: str
    current_question_index: int = 0
    interview_completed: bool = False
    chat_history: List[str] = []
    
class ExitInterviewSummary(BaseModel):
    top_reasons_for_exit: List[str] = Field(description="Primary reasons the employee is leaving.")
    employee_sentiment: str = Field(description="Overall sentiment: Positive, Neutral, or Negative.")
    improvement_suggestions: List[str] = Field(description="Areas for the company to improve.")
    manager_team_relationship: str = Field(description="Relationship with manager and team.")
    would_recommend: bool = Field(description="Would the employee recommend the company.")
