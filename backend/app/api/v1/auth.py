from fastapi import APIRouter, Response, status

from app.api.dependencies import DatabaseSession, CurrentUser

from app.schemas.auth import (
    RegisterRequest,
    LoginRequest,
    UserResponse,
    TokenResponse,
    RefreshTokenRequest,
    LogoutRequest,
)

from app.schemas.error import ErrorResponse

from app.services.authentication_service import AuthenticationService


router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    responses={409: {"model": ErrorResponse, "description": "Account already exists"}},
)
def register(request: RegisterRequest, db: DatabaseSession) -> UserResponse:

    service = AuthenticationService(db)

    return service.register(request)


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    responses={401: {"model": ErrorResponse, "description": "Invalid credentials"}},
)
def login(
    request: LoginRequest, db: DatabaseSession, response: Response
) -> TokenResponse:

    service = AuthenticationService(db)

    tokens = service.login(request)

    response.headers["Cache-Control"] = "no-store"

    response.headers["Pragma"] = "no-cache"

    return tokens


@router.get(
    "/me",
    response_model=UserResponse,
    responses={401: {"model": ErrorResponse, "description": "Authentication required"}},
)
def get_me(current_user: CurrentUser) -> UserResponse:

    return UserResponse.model_validate(current_user)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    responses={
        401: {"model": ErrorResponse, "description": "Invalid or expired refresh token"}
    },
)
def refresh(
    request: RefreshTokenRequest, db: DatabaseSession, response: Response
) -> TokenResponse:

    service = AuthenticationService(db)

    tokens = service.refresh(request)

    response.headers["Cache-Control"] = "no-store"

    response.headers["Pragma"] = "no-cache"

    return tokens


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={
        401: {"model": ErrorResponse, "description": "Invalid or expired refresh token"}
    },
)
def logout(request: LogoutRequest, db: DatabaseSession) -> Response:

    service = AuthenticationService(db)

    service.logout(request)

    return Response(status_code=status.HTTP_204_NO_CONTENT)
