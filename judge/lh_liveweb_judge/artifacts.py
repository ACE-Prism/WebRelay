"""The files a run delivered: which of them count, and how one is shown to the judge."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .protocol import JudgeInput


SCRATCH_FILE_NAMES = {"todo.md", "results.md"}


ARTIFACT_TYPE_ALIASES = {
    "image": {"png", "jpg", "jpeg", "webp", "gif", "svg", "pdf"},
    "jpg": {"jpg", "jpeg"},
    "jpeg": {"jpg", "jpeg"},
    "html": {"html", "htm"},
    "htm": {"html", "htm"},
    "screenshot": {"png", "jpg", "jpeg", "webp"},
    "csv": {"csv", "zip", "xlsx"},
    "zip": {"zip", "csv"},
    "xlsx": {"xlsx", "csv"},
    "xml": {"xml", "drawio"},
    "drawio": {"drawio", "xml"},
    "geojson": {"geojson", "json"},
}


INCOMPLETE_DOWNLOAD_SUFFIXES = (
    ".crdownload",
    ".part",
    ".tmp",
    ".download",
)


JUDGE_IMAGE_MIME_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}


def _ext_of(path: Any) -> str:
    """Lowercase file extension without the dot, or '' if none."""
    text = str(path or "")
    base = text.split("?", 1)[0].rstrip("/").split("/")[-1]
    if "." in base:
        return base.rsplit(".", 1)[1].lower()
    return ""


def load_artifact_manifest(run_dir: Path, intent_id: str) -> dict[str, Any] | None:
    """Load the per-task artifact manifest written by the runner, if present."""
    manifest_path = run_dir / "artifacts" / intent_id / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _verify_paths(paths: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Split candidate artifact paths into (verified-on-disk, stale/missing).

    Verified entries carry name/path/ext/size; stale are paths that were recorded
    (e.g. in history attachments) but no longer exist on disk.
    """
    verified: list[dict[str, Any]] = []
    stale: list[str] = []
    seen: set[str] = set()
    for raw in paths or []:
        p = str(raw)
        if not p or p in seen:
            continue
        seen.add(p)
        try:
            exists = os.path.isfile(p)
        except OSError:
            exists = False
        if not exists:
            stale.append(p)
            continue
        name = os.path.basename(p)
        try:
            size = os.path.getsize(p)
        except OSError:
            size = None
        verified.append(
            {"name": name, "path": p, "ext": _ext_of(name), "size_bytes": size}
        )
    return verified, stale


_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_.]*)\}")


def _bind_pattern_placeholders(
    patterns: list[str], gold_values: Mapping[str, Any] | None
) -> tuple[list[str], list[str]]:
    """Resolve ``{field_id}`` in artifact filename patterns against gold.

    Substituted values are regex-escaped. A placeholder with no gold value leaves the pattern
    unbound and is reported instead of being dropped.
    """

    if not patterns:
        return [], []
    values = gold_values or {}
    bound: list[str] = []
    unresolved: list[str] = []
    for pattern in patterns:
        missing = [
            name for name in _PLACEHOLDER.findall(pattern) if values.get(name) is None
        ]
        if missing:
            unresolved.extend(missing)
            continue
        bound.append(
            _PLACEHOLDER.sub(
                lambda match: re.escape(str(values[match.group(1)])), pattern
            )
        )
    return bound, sorted(set(unresolved))


def file_artifact_coverage(
    expected_artifacts: Any,
    attachments: Any,
    attachment_exts: Any,
    files_written: Any,
    manifest: dict[str, Any] | None = None,
    artifact_binding: dict[str, Any] | None = None,
    gold_values: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare produced file artifacts against optionally-declared expected types.

    Agent-internal scratch files (todo.md / results.md) are excluded from the
    deliverable set. When no expected_artifacts are declared, this only reports
    what was produced and never affects scoring (backward compatible).
    """
    manifest_used = False
    if manifest and isinstance(manifest.get("files"), list):
        manifest_used = True
        manifest_verified: list[dict[str, Any]] = []
        stale: list[str] = []
        for f in manifest["files"]:
            if not isinstance(f, dict) or not f.get("path"):
                continue
            path = str(f["path"])
            if os.path.isfile(path):
                item = dict(f)
                item.setdefault("name", os.path.basename(path))
                item.setdefault("ext", _ext_of(path))
                manifest_verified.append(item)
            else:
                stale.append(path)
        verified = manifest_verified
    else:
        candidate_paths: list[str] = []
        for a in attachments or []:
            candidate_paths.append(str(a))
        for w in files_written or []:
            candidate_paths.append(str(w))
        verified, stale = _verify_paths(candidate_paths)

    def _is_incomplete_download(path: str) -> bool:
        name = os.path.basename(path).lower()
        if name.endswith(INCOMPLETE_DOWNLOAD_SUFFIXES):
            return True
        try:
            if os.path.isfile(path) and os.path.getsize(path) <= 0:
                return True
        except OSError:
            return True
        return False

    deliverable = [
        f
        for f in verified
        if os.path.basename(f["path"]).lower() not in SCRATCH_FILE_NAMES
        and not f.get("is_harness_evidence")
        and not _is_incomplete_download(str(f.get("path") or ""))
    ]
    harness_evidence = [
        f
        for f in verified
        if os.path.basename(f["path"]).lower() not in SCRATCH_FILE_NAMES
        and f.get("is_harness_evidence")
    ]
    scratch = [
        f["name"]
        for f in verified
        if os.path.basename(f["path"]).lower() in SCRATCH_FILE_NAMES
    ]

    produced = [f["path"] for f in deliverable]
    produced_exts = sorted({f["ext"] for f in deliverable if f["ext"]})
    harness_paths = [f["path"] for f in harness_evidence]
    harness_exts = sorted({f["ext"] for f in harness_evidence if f["ext"]})
    artifact_present = bool(deliverable)

    expected = [
        str(e).lower().lstrip(".") for e in (expected_artifacts or []) if str(e).strip()
    ]

    base = {
        "artifact_source": "manifest" if manifest_used else "history",
        "produced_artifacts": produced,
        "produced_artifacts_verified": deliverable,
        "produced_artifact_exts": produced_exts,
        "harness_evidence_artifacts": harness_paths,
        "harness_evidence_artifacts_verified": harness_evidence,
        "harness_evidence_exts": harness_exts,
        "harness_html_present": any(
            f["ext"] in {"html", "htm"} for f in harness_evidence
        ),
        "harness_screenshot_present": any(
            f["ext"] in {"png", "jpg", "jpeg", "webp"} for f in harness_evidence
        ),
        "artifact_present": artifact_present,
        "stale_artifact_paths": stale,
        "scratch_files_ignored": scratch,
    }

    if not expected:
        base.update(
            {
                "expected_artifacts": [],
                "expected_artifact_match": None,
                "missing_artifact_types": [],
            }
        )
        return base

    seen_exts = set(produced_exts)
    missing = [
        e for e in expected if not (ARTIFACT_TYPE_ALIASES.get(e, {e}) & seen_exts)
    ]
    ext_match = not missing

    binding = artifact_binding if isinstance(artifact_binding, dict) else {}
    raw_patterns = [
        str(p).strip()
        for p in (binding.get("name_pattern") or binding.get("name_patterns") or [])
        if str(p).strip()
    ]
    name_patterns, unresolved_placeholders = _bind_pattern_placeholders(
        raw_patterns, gold_values
    )
    min_bytes = binding.get("min_bytes")
    require_download = bool(binding.get("require_download_source"))
    if require_download:
        deliverable = [
            f for f in deliverable if str(f.get("source") or "") == "download"
        ]
    binding_match: bool | None = None
    binding_matched_files: list[str] = []
    if name_patterns:
        compiled = [re.compile(p) for p in name_patterns]
        for f in deliverable:
            name = os.path.basename(str(f.get("path") or ""))
            if not any(rx.search(name) for rx in compiled):
                continue
            if isinstance(min_bytes, (int, float)) and min_bytes > 0:
                try:
                    if os.path.getsize(f["path"]) < min_bytes:
                        continue
                except OSError:
                    continue
            binding_matched_files.append(name)
        binding_match = all(
            any(
                rx.search(os.path.basename(str(f.get("path") or "")))
                for f in deliverable
                if not (
                    isinstance(min_bytes, (int, float))
                    and min_bytes > 0
                    and (
                        not os.path.isfile(str(f.get("path") or ""))
                        or os.path.getsize(str(f.get("path") or "")) < min_bytes
                    )
                )
            )
            for rx in compiled
        )

    if unresolved_placeholders:
        binding_match = False

    base.update(
        {
            "expected_artifacts": expected,
            "expected_artifact_match": ext_match if binding_match is None else (ext_match and binding_match),
            "expected_artifact_ext_match": ext_match,
            "missing_artifact_types": missing,
            "artifact_binding_patterns": name_patterns,
            "artifact_binding_match": binding_match,
            "artifact_binding_matched_files": binding_matched_files,
        }
    )
    if unresolved_placeholders:
        base["artifact_binding_unresolved_fields"] = unresolved_placeholders
    return base


JUDGE_RASTERISABLE_EXTS = {"svg", "pdf"}


def _rasterise_for_judge(path: str, ext: str) -> bytes | None:
    """A PNG of a deliverable the judge cannot otherwise look at.

    The whole first page, not a chart cropped out of it. What the judge is
    being asked is whether the work was done, and a printed web page answers
    that as well as a bare chart does -- the figures are on it either way.
    Deciding in here which PDFs are "really" charts would be this function
    ruling on the deliverable instead of showing it.

    Returns None when there is nothing to show, and callers must treat that
    as not viewable rather than crediting the file unseen.
    """

    ext = ext.lower()
    if ext == "svg":
        try:
            import cairosvg
        except ImportError:
            return None
        try:
            return cairosvg.svg2png(url=path, output_width=1200)
        except Exception:  # noqa: BLE001
            return None

    if ext != "pdf":
        return None

    try:
        import pymupdf
    except ImportError:
        pymupdf = None  # type: ignore[assignment]
    if pymupdf is not None:
        try:
            with pymupdf.open(path) as document:
                if not document.page_count:
                    return None
                return document[0].get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
        except Exception:  # noqa: BLE001
            return None

    try:
        from pypdf import PdfReader

        pages = PdfReader(path).pages
        if len(pages) != 1:
            return None
        text = (pages[0].extract_text() or "").strip()
        images = list(pages[0].images)
    except Exception:  # noqa: BLE001
        return None
    if len(images) != 1 or text:
        return None
    return images[0].data


def _judge_image_part(path: str, ext: str) -> dict[str, Any] | None:
    ext = ext.lower()
    if ext in JUDGE_RASTERISABLE_EXTS:
        raster = _rasterise_for_judge(path, ext)
        if raster is None:
            return None
        encoded = base64.b64encode(raster).decode("ascii")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{encoded}"},
        }
    mime = JUDGE_IMAGE_MIME_TYPES.get(ext, "image/png")
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{encoded}"},
    }


def write_artifact_manifest(
    run_dir: Path,
    attempt: dict[str, Any],
    judge_input: JudgeInput,
) -> list[str]:
    """Link the attempt's own files under ``run_dir`` and list them there for the artifact check."""

    task_id = str(attempt["task_id"])
    files = []
    accepted_refs = []
    declared_refs = set(attempt.get("artifact_refs") or [])
    for artifact in judge_input.artifacts:
        if (
            artifact.get("artifact_id") not in declared_refs
            or artifact.get("run_id") != attempt.get("run_id")
            or artifact.get("task_id") != task_id
            or artifact.get("rollout_id") != attempt.get("rollout_id")
        ):
            continue
        path = _artifact_path(artifact, judge_input.output_root)
        if path is None:
            continue
        accepted_refs.append(str(artifact["artifact_id"]))
        metadata = artifact.get("metadata") or {}
        name = Path(str(metadata.get("name") or path.name)).name
        judge_path = run_dir / "artifact_files" / str(len(files)) / name
        judge_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            judge_path.symlink_to(path)
        except OSError:
            shutil.copy2(path, judge_path)
        files.append(
            {
                "name": name,
                "path": str(judge_path),
                "ext": str(metadata.get("ext") or path.suffix.lstrip(".")).lower(),
                "size_bytes": artifact.get("size_bytes"),
                "source": artifact.get("source"),
                "is_scratch": bool(metadata.get("is_scratch")),
                "is_harness_evidence": artifact.get("role")
                in {"harness_evidence", "observation_evidence"},
            }
        )
    if files:
        manifest_dir = run_dir / "artifacts" / task_id
        manifest_dir.mkdir(parents=True)
        (manifest_dir / "manifest.json").write_text(
            json.dumps({"files": files}, ensure_ascii=False), encoding="utf-8"
        )
    return accepted_refs


def _artifact_path(artifact: Any, output_root: Path | None) -> Path | None:
    if output_root is None:
        return None
    root = output_root.resolve()
    path = (root / str(artifact["path"])).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        return None
    return path if path.is_file() else None
