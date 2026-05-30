from __future__ import annotations

from typing import Any


def aggregate_raw_documents(handoff: dict[str, Any]) -> list[dict[str, Any]]:
    records = handoff.get("curation_payload", {}).get("records", [])
    aggregated: list[dict[str, Any]] = []

    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            continue

        content = _coerce_content(record)
        aggregated.append(
            {
                "doc_id": str(record.get("record_id") or f"doc_{index:06d}"),
                "content": content,
                "source_locator": str(record.get("source_locator") or "unknown"),
                "source_kind": str(record.get("source_kind") or "unknown"),
                "metadata": record.get("metadata", {}) if isinstance(record.get("metadata"), dict) else {},
                "raw_record": record,
            }
        )

    return aggregated


def chunk_documents(
    documents: list[dict[str, Any]],
    *,
    max_chars: int = 2800,
    overlap_chars: int = 200,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []

    for doc in documents:
        content = str(doc.get("content") or "").strip()
        if not content:
            chunks.append(
                {
                    "chunk_id": f"{doc['doc_id']}_000",
                    "text": "",
                    "documents": [doc],
                }
            )
            continue

        paragraphs = [part.strip() for part in content.split("\n\n") if part.strip()]
        if not paragraphs:
            paragraphs = [content]

        current = ""
        chunk_index = 0
        for paragraph in paragraphs:
            paragraph_text = paragraph if paragraph.endswith("\n") else paragraph + "\n"
            if current and len(current) + len(paragraph_text) > max_chars:
                chunks.append(
                    {
                        "chunk_id": f"{doc['doc_id']}_{chunk_index:03d}",
                        "text": current.strip(),
                        "documents": [doc],
                    }
                )
                chunk_index += 1
                tail = current[-overlap_chars:] if overlap_chars > 0 else ""
                current = (tail + "\n" + paragraph_text).strip()
            else:
                current += paragraph_text

        if current.strip():
            chunks.append(
                {
                    "chunk_id": f"{doc['doc_id']}_{chunk_index:03d}",
                    "text": current.strip(),
                    "documents": [doc],
                }
            )

    return chunks


def _coerce_content(record: dict[str, Any]) -> str:
    content = str(record.get("content") or "").strip()
    if content:
        return content

    input_value = str(record.get("input") or "").strip()
    output_value = str(record.get("output") or "").strip()
    if input_value and output_value:
        return f"{input_value}\nLabel: {output_value}"
    if input_value:
        return input_value
    if output_value:
        return output_value
    return ""
