from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from sqlalchemy.orm import Session

from app.core.security import decode_access_token
from app.db.database import get_db
from app.models.user import User
from app.services.auth_service import get_user_by_id

bearer_scheme = HTTPBearer(auto_error=False)


def _unauthorized_exception(detail: str) -> HTTPException:
    """Build a standard 401 Unauthorized exception with Bearer header."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Extract and validate the JWT Bearer token and return the current user."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized_exception("Authentication credentials were not provided.")

    try:
        payload = decode_access_token(credentials.credentials)
    except jwt.ExpiredSignatureError as exc:
        raise _unauthorized_exception("Access token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise _unauthorized_exception("Invalid access token.") from exc

    subject = payload.get("sub")
    if subject is None:
        raise _unauthorized_exception("Invalid token payload.")

    try:
        user_id = int(subject)
    except (TypeError, ValueError) as exc:
        raise _unauthorized_exception("Invalid token subject.") from exc

    user = get_user_by_id(db, user_id)
    if user is None:
        raise _unauthorized_exception("User associated with token no longer exists.")

    return user
