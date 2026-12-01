from email_validator import validate_email, EmailNotValidError


def normalize_email(email: str) -> str:

    if not isinstance(email, str):
        raise ValueError("Email must be a string")

    try:
        result = validate_email(email.strip(), check_deliverability=False)

    except EmailNotValidError as error:
        raise ValueError("Invalid email address") from error

    normalized_email = result.normalized.lower()

    if len(normalized_email) > 320:
        raise ValueError("Email exceeds maximum allowed length")

    return normalized_email
