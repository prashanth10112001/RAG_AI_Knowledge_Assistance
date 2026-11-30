from unittest.mock import patch


def test_liveness(client):

    response = client.get("/health/live")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "alive"

    assert data["uptime_seconds"] >= 0


def test_readiness_database_healthy(client):

    with patch(
        "app.api.health.check_database_health", return_value=True
    ) as mock_health:
        response = client.get("/health/ready")

        mock_health.assert_called_once()

    assert response.status_code == 200

    assert response.json() == {
        "status": "ready",
        "checks": {"application": "healthy", "database": "healthy"},
    }


def test_readiness_database_unavailable(client):

    with patch("app.api.health.check_database_health", return_value=False):
        response = client.get("/health/ready")

    assert response.status_code == 503

    assert response.json() == {
        "status": "not_ready",
        "checks": {"application": "healthy", "database": "unavailable"},
    }


def test_liveness_independent_of_database(client):

    with patch(
        "app.api.health.check_database_health", return_value=False
    ) as mock_health:
        response = client.get("/health/live")

        mock_health.assert_not_called()

    assert response.status_code == 200

    assert response.json()["status"] == "alive"


def test_readiness_database_recovery(client):

    with patch("app.api.health.check_database_health", side_effect=[False, True]):
        unavailable = client.get("/health/ready")

        recovered = client.get("/health/ready")

    assert unavailable.status_code == 503

    assert recovered.status_code == 200

    assert recovered.json()["status"] == "ready"
