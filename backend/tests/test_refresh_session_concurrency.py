from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest

from sqlalchemy import delete, select

from app.core.exceptions import UnauthorizedError

from app.db.session import SessionLocal

from app.models.user import User

from app.models.refresh_session import RefreshSession

from app.repositories.user_repository import UserRepository

from app.security.tokens import decode_token

from app.services.refresh_session_service import RefreshSessionService


@pytest.fixture
def committed_user():

    user_id = None

    try:
        with SessionLocal.begin() as session:
            user = UserRepository(session).create(
                email=f"concurrency-{uuid4().hex}@example.com",
                password_hash="placeholder-test-hash",
            )

            user_id = user.id

        yield user_id

    finally:
        if user_id is not None:
            with SessionLocal.begin() as session:
                session.execute(delete(User).where(User.id == user_id))


def issue_tokens(user_id):

    with SessionLocal() as session:
        service = RefreshSessionService(session)

        return service.issue_tokens(user_id)


def run_concurrently(first, second):

    barrier = Barrier(2)

    def worker(operation):

        barrier.wait(timeout=10)

        with SessionLocal() as session:
            service = RefreshSessionService(session)

            try:
                result = operation(service)

                return "success", result

            except UnauthorizedError:
                return "unauthorized", None

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(worker, first)

        second_future = executor.submit(worker, second)

        return [first_future.result(timeout=30), second_future.result(timeout=30)]


def get_family_records(refresh_token):

    claims = decode_token(refresh_token, "refresh")

    with SessionLocal() as session:
        original = session.get(RefreshSession, claims.jti)

        assert original is not None

        statement = select(RefreshSession).where(
            RefreshSession.family_id == original.family_id
        )

        records = session.scalars(statement).all()

        return [
            {
                "id": record.id,
                "revoked_at": record.revoked_at,
                "replaced_by_id": record.replaced_by_id,
            }
            for record in records
        ]


def test_concurrent_refresh_same_token(committed_user):

    tokens = issue_tokens(committed_user)

    token = tokens.refresh_token

    results = run_concurrently(
        lambda service: service.rotate(token), lambda service: service.rotate(token)
    )

    statuses = [status for status, _ in results]

    assert statuses.count("success") == 1

    assert statuses.count("unauthorized") == 1

    records = get_family_records(token)

    assert len(records) == 2

    assert all(record["revoked_at"] is not None for record in records)

    successful_tokens = next(
        result for status, result in results if status == "success"
    )

    with SessionLocal() as session:
        service = RefreshSessionService(session)

        with pytest.raises(UnauthorizedError):
            service.rotate(successful_tokens.refresh_token)


def test_concurrent_refresh_and_logout(committed_user):

    tokens = issue_tokens(committed_user)

    token = tokens.refresh_token

    refresh_result, logout_result = run_concurrently(
        lambda service: service.rotate(token),
        lambda service: service.revoke_session(token),
    )

    assert logout_result[0] == "success"

    assert refresh_result[0] in ("success", "unauthorized")

    records = get_family_records(token)

    assert len(records) in (1, 2)

    assert all(record["revoked_at"] is not None for record in records)


def test_concurrent_independent_sessions(committed_user):

    first = issue_tokens(committed_user)

    second = issue_tokens(committed_user)

    results = run_concurrently(
        lambda service: service.rotate(first.refresh_token),
        lambda service: service.rotate(second.refresh_token),
    )

    assert all(status == "success" for status, _ in results)

    for token in (first.refresh_token, second.refresh_token):
        records = get_family_records(token)

        assert len(records) == 2

        assert sum(record["revoked_at"] is None for record in records) == 1


def test_concurrent_replay_and_rotation(committed_user):

    original = issue_tokens(committed_user)

    with SessionLocal() as session:
        service = RefreshSessionService(session)

        rotated = service.rotate(original.refresh_token)

    replay_result, rotation_result = run_concurrently(
        lambda service: service.rotate(original.refresh_token),
        lambda service: service.rotate(rotated.refresh_token),
    )

    assert replay_result[0] == "unauthorized"

    assert rotation_result[0] in ("success", "unauthorized")

    records = get_family_records(original.refresh_token)

    assert len(records) in (2, 3)

    assert all(record["revoked_at"] is not None for record in records)
