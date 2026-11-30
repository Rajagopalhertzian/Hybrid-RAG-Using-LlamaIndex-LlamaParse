"""Document upload and ingestion job status routes."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import aiofiles
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel

from src.api.dependencies import (
    User,
    get_current_user,
    get_input_sanitizer,
    verify_tenant_access,
)
from src.security.guardrails import MAX_FILE_SIZE_BYTES, InputSanitizer
from src.workers.tasks import get_task_status, run_ingestion_task

router = APIRouter(prefix="/upload", tags=["Ingestion"])

UPLOAD_DIR = Path("data/uploads")


class UploadResponse(BaseModel):
    """Response returned after queuing a document ingestion task."""

    job_id: str
    filename: str
    tenant_id: str
    status: str = "pending"
    message: str = "Document queued for ingestion"


class TaskStatusResponse(BaseModel):
    """Ingestion task status payload."""

    job_id: str
    status: str
    detail: str | None = None
    updated_at: str | None = None
    metadata: dict[str, Any] | None = None


@router.post("", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    file: UploadFile = File(...),
    tenant_id: str | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    sanitizer: InputSanitizer = Depends(get_input_sanitizer),
) -> UploadResponse:
    """Upload a document (PDF, DOCX, TXT, MD) and enqueue async ingestion."""
    effective_tenant = verify_tenant_access(current_user, tenant_id)
    filename = Path(file.filename or "uploaded_file").name

    content = await file.read()
    size = len(content)
    if size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if not sanitizer.validate_file(
        filename=filename,
        content_type=file.content_type or "",
        size=size,
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid file '{filename}'. Allowed types: PDF, DOCX, TXT, MD. "
                f"Max size: {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
            ),
        )

    tenant_dir = UPLOAD_DIR / effective_tenant
    tenant_dir.mkdir(parents=True, exist_ok=True)
    dest_path = tenant_dir / f"{uuid.uuid4().hex[:8]}_{filename}"

    async with aiofiles.open(dest_path, "wb") as out_file:
        await out_file.write(content)

    job_id = run_ingestion_task(
        file_path=str(dest_path),
        tenant_id=effective_tenant,
        metadata={"original_filename": filename, "uploaded_by": current_user.username},
    )

    return UploadResponse(
        job_id=job_id,
        filename=filename,
        tenant_id=effective_tenant,
    )


@router.get("/status/{job_id}", response_model=TaskStatusResponse)
async def check_upload_status(
    job_id: str,
    current_user: User = Depends(get_current_user),
) -> TaskStatusResponse:
    """Poll the status of an asynchronous ingestion job."""
    task_info = get_task_status(job_id)
    if task_info is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ingestion job '{job_id}' not found",
        )

    meta = task_info.get("metadata") or {}
    task_tenant = meta.get("tenant_id")
    if task_tenant and task_tenant != current_user.tenant_id and "admin" not in current_user.roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: job belongs to another tenant",
        )

    return TaskStatusResponse(
        job_id=job_id,
        status=task_info.get("status", "unknown"),
        detail=task_info.get("detail"),
        updated_at=task_info.get("updated_at"),
        metadata=meta,
    )
