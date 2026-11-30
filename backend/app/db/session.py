from sqlalchemy import URL, create_engine, event

from sqlalchemy.orm import sessionmaker

from pgvector.psycopg import register_vector

from app.core.config import settings


DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=settings.db_user,
    password=settings.postgres_password.get_secret_value(),
    host=settings.db_host,
    port=settings.db_port,
    database=settings.db_name,
)


engine = create_engine(
    DATABASE_URL,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_timeout=settings.db_pool_timeout,
    pool_recycle=settings.db_pool_recycle,
    pool_pre_ping=settings.db_pool_pre_ping,
    connect_args={"connect_timeout": settings.db_connect_timeout},
    echo=False,
    hide_parameters=True,
)


@event.listens_for(engine, "connect")
def configure_connection(dbapi_connection, connection_record):

    original_autocommit = dbapi_connection.autocommit

    try:
        dbapi_connection.autocommit = True

        register_vector(dbapi_connection)

        with dbapi_connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT set_config(
                    'hnsw.ef_search',
                    %s,
                    false
                );
                """,
                (str(settings.hnsw_ef_search),),
            )

    finally:
        dbapi_connection.autocommit = original_autocommit


SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
