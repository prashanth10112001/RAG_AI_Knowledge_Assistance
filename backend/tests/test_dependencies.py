from unittest.mock import MagicMock, patch

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.dependencies import DatabaseSession, get_db


def test_get_db_session_lifecycle():

    factory = MagicMock()

    session = factory.return_value.__enter__.return_value

    with patch("app.api.dependencies.SessionLocal", factory):
        dependency = get_db()

        assert next(dependency) is session

        factory.assert_called_once_with()

        factory.return_value.__exit__.assert_not_called()

        with pytest.raises(StopIteration):
            next(dependency)

        factory.return_value.__exit__.assert_called_once()


def test_get_db_exception_cleanup():

    factory = MagicMock()

    with patch("app.api.dependencies.SessionLocal", factory):
        dependency = get_db()

        next(dependency)

        with pytest.raises(RuntimeError, match="Simulated failure"):
            dependency.throw(RuntimeError("Simulated failure"))

        factory.return_value.__exit__.assert_called_once()


def test_get_db_independent_sessions():

    first_context = MagicMock()
    second_context = MagicMock()

    with patch(
        "app.api.dependencies.SessionLocal", side_effect=[first_context, second_context]
    ):
        first = get_db()
        second = get_db()

        try:
            assert next(first) is not next(second)

        finally:
            first.close()
            second.close()

    first_context.__exit__.assert_called_once()

    second_context.__exit__.assert_called_once()


def test_database_dependency_injection():

    application = FastAPI()

    fake_session = MagicMock()

    @application.get("/test-db")
    def test_endpoint(db: DatabaseSession):

        return {"injected": db is fake_session}

    application.dependency_overrides[get_db] = lambda: fake_session

    with TestClient(application) as client:
        response = client.get("/test-db")

    assert response.status_code == 200

    assert response.json() == {"injected": True}
