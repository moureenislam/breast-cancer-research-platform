from datetime import datetime, timedelta, timezone
from uuid import uuid4
import jwt
from jwt import PyJWTError
from passlib.context import CryptContext
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session
from app.core.config import settings
from app.core.database import get_db
from app.models.entities import RevokedToken, User

ALGORITHM = "HS256"
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer = HTTPBearer(auto_error=False)

def hash_password(password: str) -> str:
    return pwd_context.hash(password)

def verify_password(password: str, hashed: str) -> bool:
    try:
        return pwd_context.verify(password, hashed)
    except (TypeError, ValueError):
        return False

def issue_token(user_id: int, token_version: int = 0) -> str:
    if len(settings.secret_key) < 32:
        raise HTTPException(503, "Authentication is not configured: SECRET_KEY must contain at least 32 characters")
    expires = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes)
    claims = {"sub": str(user_id), "jti": uuid4().hex, "tv": token_version, "exp": expires}
    return jwt.encode(claims, settings.secret_key, algorithm=ALGORITHM)

def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db)) -> User:
    denied = HTTPException(status_code=401, detail="Invalid, revoked, or expired access token", headers={"WWW-Authenticate": "Bearer"})
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise denied
    try:
        payload = decode_token(credentials.credentials)
        user_id, jti = int(payload.get("sub", "")), payload.get("jti")
    except (PyJWTError, ValueError, TypeError):
        raise denied
    if not jti or db.get(RevokedToken, jti):
        raise denied
    user = db.get(User, user_id)
    if not user or not user.is_active or payload.get("tv") != user.token_version:
        raise denied
    return user

def decode_token(token: str) -> dict:
    """Verify signature and expiry; raises PyJWTError on any problem."""
    return jwt.decode(token, settings.secret_key, algorithms=[ALGORITHM])

def require_admin(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Administrator role required")
    return user
