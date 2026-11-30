class AppError(Exception):
    code = "APPLICATION_ERROR"

    default_message = "An application error occurred"

    def __init__(self, message: str | None = None):

        self.message = message if message is not None else self.default_message

        super().__init__(self.message)


class BadRequestError(AppError):
    code = "BAD_REQUEST"

    default_message = "Invalid request"


class UnauthorizedError(AppError):
    code = "UNAUTHORIZED"

    default_message = "Authentication required"


class ForbiddenError(AppError):
    code = "FORBIDDEN"

    default_message = "Access denied"


class NotFoundError(AppError):
    code = "NOT_FOUND"

    default_message = "Resource not found"


class ConflictError(AppError):
    code = "CONFLICT"

    default_message = "Resource conflict"


class RateLimitError(AppError):
    code = "RATE_LIMIT_EXCEEDED"

    default_message = "Too many requests"


class ServiceUnavailableError(AppError):
    code = "SERVICE_UNAVAILABLE"

    default_message = "Service temporarily unavailable"
