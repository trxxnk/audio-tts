from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from fastapi.responses import JSONResponse


def error_body(
    message: str,
    *,
    code: str,
    err_type: str = "invalid_request_error",
    param: str | None = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {
        "message": message,
        "type": err_type,
        "code": code,
    }
    if param is not None:
        err["param"] = param
    return {"error": err}


def api_error(
    status: int,
    message: str,
    *,
    code: str,
    err_type: str = "invalid_request_error",
    param: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=error_body(message, code=code, err_type=err_type, param=param),
    )


def raise_api_error(
    status: int,
    message: str,
    *,
    code: str,
    err_type: str = "invalid_request_error",
    param: str | None = None,
) -> None:
    raise HTTPException(
        status_code=status,
        detail=error_body(message, code=code, err_type=err_type, param=param)["error"],
    )
