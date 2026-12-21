from fastapi import HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.security import (
    create_access_token,
    hash_password,
    verify_password,
)
from app.models.user import User
from app.schemas.auth import UserLoginRequest, UserRegisterRequest


def get_user_by_email(db: Session, email: str) -> User | None:
    """Fetch a user by normalized email address."""
    normalized_email = email.strip().lower()
    return db.query(User).filter(User.email == normalized_email).first()


def get_user_by_id(db: Session, user_id: int) -> User | None:
    """Fetch a user by primary key ID."""
    return db.query(User).filter(User.id == user_id).first()


def register_user(db: Session, user_data: UserRegisterRequest) -> User:
    """Create a new user account after checking for duplicate email."""
    normalized_email = user_data.email.strip().lower()
    existing_user = get_user_by_email(db, normalized_email)
    if existing_user is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email is already registered.",
        )

    new_user = User(
        name=user_data.name,
        email=normalized_email,
        hashed_password=hash_password(user_data.password),
    )

    try:
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with this email is already registered.",
        ) from exc

    return new_user


def authenticate_user(db: Session, login_data: UserLoginRequest) -> User:
    """Validate user credentials and return the matching user."""
    user = get_user_by_email(db, login_data.email)
    if user is None or not verify_password(
        login_data.password, user.hashed_password
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def create_user_access_token(user: User) -> str:
    """Generate a JWT access token for an authenticated user."""
    return create_access_token(
        subject=str(user.id),
        extra_claims={"email": user.email},
    )
