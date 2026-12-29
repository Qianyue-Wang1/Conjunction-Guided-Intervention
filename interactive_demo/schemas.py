from typing import List, Dict, Optional
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    session_id: str
    model: str
    messages: List[Dict]
    temperature: float = 0.0
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stream: bool = True

    feedback_type: Optional[str] = Field(
        None,
        #pattern=r'^(Yes|No|Continue)$',
        description="Feedback template key"
    )
    feedback_message: Optional[str] = None

    @field_validator('feedback_message')
    @classmethod
    def strip_feedback_message(cls, value):
        return value.strip() if isinstance(value, str) else value

