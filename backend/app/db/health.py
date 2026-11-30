import logging

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.db.session import engine


logger = logging.getLogger(__name__)


def check_database_health() -> bool:

    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT 1")).scalar_one()

        return result == 1

    except SQLAlchemyError as error:
        logger.warning("Database health check failed: %s", type(error).__name__)

        return False
