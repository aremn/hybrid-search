import os

import psycopg


def test_pytest_uses_a_separate_database(database_url):
    with (
        psycopg.connect(os.environ["TEST_DATABASE_URL"]) as original,
        psycopg.connect(database_url) as temporary,
    ):
        assert temporary.info.dbname != original.info.dbname
