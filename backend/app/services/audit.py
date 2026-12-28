from sqlalchemy.orm import Session
from app.models.entities import AuditLog

def record(db: Session, user_id: int | None, action: str, resource_type: str, resource_id: str | int | None = None) -> None:
    db.add(AuditLog(user_id=user_id, action=action, resource_type=resource_type, resource_id=str(resource_id) if resource_id is not None else None))
