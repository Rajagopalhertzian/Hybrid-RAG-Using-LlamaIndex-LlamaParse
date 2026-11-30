"""Document management routes (list, inspect, update, delete)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import aiofiles
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel

from src.api.dependencies import (
    User,
    get_cache_manager,
    get_current_user,
    get_ingestion_pipeline,
    get_input_sanitizer,
    verify_tenant_access,
)
from src.cache.cache_manager import CacheManager
from src.core.ingestion import IngestionPipeline
from src.security.guardrails import InputSanitizer

router = APIRouter(prefix="/documents", tags=["Documents"])

UPLOAD_DIR = Path("data/uploads")


class DocumentInfo(BaseModel):
    """API representation of an indexed document."""

    id: str
    filename: str
    tenant_id: str
    chunk_count: int
    ingested_at: str
    metadata: dict[str, Any] = {}


class DocumentListResponse(BaseModel):
    """List of documents for a tenant."""

    documents: list[DocumentInfo]
    total: int


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    tenant_id: str | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> DocumentListResponse:
    """List all indexed documents belonging to the caller's tenant."""
    effective_tenant = verify_tenant_access(current_user, tenant_id)
    records = pipeline.registry.list_all(tenant_id=effective_tenant)
    docs = [
        DocumentInfo(
            id=r.doc_id,
            filename=r.metadata.get("original_filename", r.file_name),
            tenant_id=r.tenant_id,
            chunk_count=r.chunk_count,
            ingested_at=r.ingested_at,
            metadata=r.metadata,
        )
        for r in records
    ]
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get("/{doc_id}", response_model=DocumentInfo)
async def get_document(
    doc_id: str,
    current_user: User = Depends(get_current_user),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> DocumentInfo:
    """Fetch metadata for a single document by ID."""
    record = pipeline.registry.get(doc_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found",
        )
    verify_tenant_access(current_user, record.tenant_id)
    return DocumentInfo(
        id=record.doc_id,
        filename=record.metadata.get("original_filename", record.file_name),
        tenant_id=record.tenant_id,
        chunk_count=record.chunk_count,
        ingested_at=record.ingested_at,
        metadata=record.metadata,
    )


@router.delete("/{doc_id}", status_code=status.HTTP_200_OK)
async def delete_document(
    doc_id: str,
    current_user: User = Depends(get_current_user),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    cache: CacheManager = Depends(get_cache_manager),
) -> dict[str, str]:
    """Delete a document from both the vector store and document registry."""
    record = pipeline.registry.get(doc_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found",
        )
    verify_tenant_access(current_user, record.tenant_id)

    deleted = pipeline.delete_document(doc_id=doc_id, tenant_id=record.tenant_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' could not be deleted",
        )

    if record.file_path:
        Path(record.file_path).unlink(missing_ok=True)

    cache.invalidate_tenant_cache(record.tenant_id)
    return {"status": "deleted", "doc_id": doc_id}


@router.put("/{doc_id}", response_model=DocumentInfo)
async def update_document(
    doc_id: str,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    sanitizer: InputSanitizer = Depends(get_input_sanitizer),
    cache: CacheManager = Depends(get_cache_manager),
) -> DocumentInfo:
    """Replace an existing document with a newly uploaded version."""
    existing = pipeline.registry.get(doc_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found",
        )
    verify_tenant_access(current_user, existing.tenant_id)

    filename = Path(file.filename or "updated_file").name
    content = await file.read()
    if not content or not sanitizer.validate_file(filename, file.content_type or "", len(content)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid replacement file.",
        )

    tenant_dir = UPLOAD_DIR / existing.tenant_id
    tenant_dir.mkdir(parents=True, exist_ok=True)
    dest_path = tenant_dir / f"{uuid.uuid4().hex[:8]}_{filename}"
    async with aiofiles.open(dest_path, "wb") as out_file:
        await out_file.write(content)

    result = await pipeline.update_document(
        file_path=str(dest_path),
        doc_id=doc_id,
        tenant_id=existing.tenant_id,
        metadata={"original_filename": filename, "updated_by": current_user.username},
    )
    if result.status != "success":
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=result.error or "Document update failed",
        )

    cache.invalidate_tenant_cache(existing.tenant_id)
    new_record = pipeline.registry.get(result.doc_id)
    assert new_record is not None
    return DocumentInfo(
        id=new_record.doc_id,
        filename=new_record.metadata.get("original_filename", new_record.file_name),
        tenant_id=new_record.tenant_id,
        chunk_count=new_record.chunk_count,
        ingested_at=new_record.ingested_at,
        metadata=new_record.metadata,
    )
