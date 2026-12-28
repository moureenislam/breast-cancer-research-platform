from datetime import date, datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

def validate_password(value: str) -> str:
    if len(value.encode("utf-8")) > 72:
        raise ValueError("Password must be at most 72 UTF-8 bytes")
    if not any(ch.isalpha() for ch in value) or not any(ch.isdigit() for ch in value):
        raise ValueError("Password must contain at least one letter and one number")
    return value

class RegisterInput(BaseModel):
    full_name: str = Field(min_length=1, max_length=160)
    email: EmailStr
    password: str = Field(min_length=12, max_length=72)
    _password_strength = field_validator("password")(validate_password)

class LoginInput(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

class PasswordChange(BaseModel):
    current_password: str
    new_password: str = Field(min_length=12, max_length=72)
    _password_strength = field_validator("new_password")(validate_password)

class UserView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    full_name: str
    email: str
    role: str
    created_at: datetime
    last_login: datetime | None = None
    is_active: bool = True

class AdminUserPatch(BaseModel):
    role: str | None = None
    is_active: bool | None = None

class TokenView(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserView

class PatientInput(BaseModel):
    patient_code: str = Field(min_length=1, max_length=64)
    display_name: str = Field(min_length=1, max_length=160)
    birth_date: date | None = None
    sex: str | None = Field(default=None, max_length=32)
    notes: str | None = Field(default=None, max_length=5000)

class PatientPatch(BaseModel):
    patient_code: str | None = Field(default=None, min_length=1, max_length=64)
    display_name: str | None = Field(default=None, min_length=1, max_length=160)
    birth_date: date | None = None
    sex: str | None = Field(default=None, max_length=32)
    notes: str | None = Field(default=None, max_length=5000)

class PatientView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    patient_code: str
    display_name: str
    birth_date: date | None
    sex: str | None
    notes: str | None
    created_at: datetime
    updated_at: datetime

class PatientList(BaseModel):
    items: list[PatientView]
    total: int

class AnalysisInput(BaseModel):
    study_id: int = Field(gt=0)

class ProfilePatch(BaseModel):
    full_name: str = Field(min_length=1, max_length=160)

class StudyPatch(BaseModel):
    scan_date: date | None = None
    breast_side: Literal["left", "right"] | None = None

    @field_validator("scan_date")
    @classmethod
    def not_in_future(cls, value: date | None) -> date | None:
        if value and value > date.today():
            raise ValueError("The scan date cannot be in the future")
        return value

class ReviewInput(BaseModel):
    label: Literal["malignant", "benign", "normal", "unsure"] | None = None
    note: str | None = Field(default=None, max_length=2000)

class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)

class ChatInput(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[ChatTurn] = Field(default=[], max_length=20)
