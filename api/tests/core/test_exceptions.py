import sqlite3
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid1

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from src.core.exceptions import (
    UnhandledExceptionMiddleware,
    register_exception_handlers,
)


def test_unhandled_500_response_includes_cors_headers():
    test_app = FastAPI()
    test_app.add_middleware(UnhandledExceptionMiddleware)
    test_app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_exception_handlers(test_app)

    @test_app.get("/boom")
    async def boom():
        raise RuntimeError("unexpected failure")

    with TestClient(test_app) as test_client:
        res = test_client.get(
            "/boom",
            headers={"Origin": "http://localhost:3000"},
        )

    assert res.status_code == 500
    assert res.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert res.json() == {
        "error": {
            "code": "INTERNAL_SERVER_ERROR",
            "message": "Internal server error",
        }
    }


def test_validation_error_messages(client: TestClient):
    # string_too_short with min_length=2
    short_name = client.post("/systems", json={"name": "a"})
    assert short_name.status_code == 422
    assert short_name.json()["error"]["fields"] == {
        "name": "Must be at least 2 characters"
    }

    # string_too_short with min_length=1
    empty_ext = client.post("/sources", json={"platform": "youtube", "externalId": ""})
    assert empty_ext.status_code == 422
    assert empty_ext.json()["error"]["fields"] == {
        "externalId": "This field is required"
    }

    # value_error from reject_none validator
    system = client.post("/systems", json={"name": "Valid Name"}).json()
    null_name = client.patch(f"/systems/{system['id']}", json={"name": None})
    assert null_name.status_code == 422
    assert null_name.json()["error"]["fields"] == {"name": "This field cannot be null"}

    # uuid_version (UUIDv1 passed where UUID4 is required)
    bad_uuid_version = client.post(
        "/sources",
        json={
            "systemId": str(uuid1()),
            "platform": "youtube",
            "externalId": "UC_uuid1",
        },
    )
    assert bad_uuid_version.status_code == 422
    assert bad_uuid_version.json()["error"]["fields"] == {
        "systemId": "Invalid ID format"
    }


def test_is_foreign_key_violation_detects_sqlite_and_postgres(db_path: Path):
    from src.core.database import is_foreign_key_violation

    sqlite_exc = IntegrityError(
        "INSERT",
        {},
        SimpleNamespace(sqlite_errorcode=sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY),
    )
    pg_sqlstate_exc = IntegrityError("INSERT", {}, SimpleNamespace(sqlstate="23503"))
    pg_pgcode_exc = IntegrityError("INSERT", {}, SimpleNamespace(pgcode="23503"))
    unique_exc = IntegrityError(
        "INSERT",
        {},
        SimpleNamespace(sqlite_errorcode=sqlite3.SQLITE_CONSTRAINT_UNIQUE),
    )

    assert is_foreign_key_violation(sqlite_exc) is True
    assert is_foreign_key_violation(pg_sqlstate_exc) is True
    assert is_foreign_key_violation(pg_pgcode_exc) is True
    assert is_foreign_key_violation(unique_exc) is False
