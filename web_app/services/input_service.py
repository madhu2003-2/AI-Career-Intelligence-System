"""Normalize uploaded files or pasted text without changing the original input."""
from pathlib import Path

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARS = 200_000
MIN_TEXT_CHARS = 40
SUPPORTED_EXTENSIONS = ('pdf', 'docx', 'doc', 'txt', 'png', 'jpg', 'jpeg')


class InputError(ValueError):
    pass


def read_input(kind: str, name: str, data: bytes, workdir: Path) -> str:
    from resume_extractor import extract_resume_text, normalize_text
    kind = kind.lower().lstrip('.')
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise InputError('Choose a nonempty resume smaller than 20 MB.')
    if kind == 'text':
        text = normalize_text(data.decode('utf-8'))
    else:
        if kind not in SUPPORTED_EXTENSIONS:
            raise InputError('Unsupported resume format.')
        # Never use an uploaded filename as a filesystem path or database identity.
        path = workdir / ('input.' + kind)
        path.write_bytes(data)
        text = extract_resume_text(path)
    if len(text.strip()) < MIN_TEXT_CHARS:
        raise InputError('Too little readable text was found. Please use a clearer resume.')
    if len(text) > MAX_TEXT_CHARS:
        raise InputError('This document is too long for a resume. Please upload the resume only.')
    return text
