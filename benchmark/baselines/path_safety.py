"""Descriptor-rooted path and durability primitives for sealed artifacts."""

from __future__ import annotations

import os
import stat
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator


class ArtifactPathError(ValueError):
    """An artifact path is ambiguous, escaping, or symlink-backed."""


class ArtifactNotFoundError(ArtifactPathError):
    """A securely traversed required component was absent."""


_DIRECTORY_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_FILE_NOFOLLOW_FLAGS = (
    getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NONBLOCK", 0)
)


def _after_open_directory_component(path: Path, descriptor: int) -> None:
    """Fault-injection hook; production intentionally does nothing."""


def _lexical_absolute(path: os.PathLike[str] | str) -> Path:
    return Path(os.path.abspath(os.fspath(Path(path).expanduser())))


def safe_component(value: object, *, label: str) -> str:
    """Return one portable non-special path component or fail closed."""

    if not isinstance(value, str) or not value or value != value.strip():
        raise ArtifactPathError(f"{label} must be a non-empty canonical string")
    if value in {".", ".."} or "\x00" in value or "/" in value or "\\" in value:
        raise ArtifactPathError(f"{label} must be one safe path component: {value!r}")
    candidate = Path(value)
    if candidate.is_absolute() or len(candidate.parts) != 1 or candidate.name != value:
        raise ArtifactPathError(f"{label} must be one safe path component: {value!r}")
    return value


def _open_child_directory(
    parent_fd: int,
    component: str,
    *,
    current_path: Path,
    create: bool,
    label: str,
) -> int:
    try:
        child_fd = os.open(component, _DIRECTORY_FLAGS, dir_fd=parent_fd)
    except FileNotFoundError:
        if not create:
            raise ArtifactNotFoundError(
                f"{label} does not exist: {current_path / component}"
            )
        try:
            os.mkdir(component, 0o755, dir_fd=parent_fd)
            created = True
        except FileExistsError:
            created = False
        if created:
            os.fsync(parent_fd)
        try:
            child_fd = os.open(component, _DIRECTORY_FLAGS, dir_fd=parent_fd)
        except OSError as exc:
            raise ArtifactPathError(
                f"{label} cannot safely open created directory "
                f"{current_path / component}: {exc}"
            ) from exc
    except OSError as exc:
        raise ArtifactPathError(
            f"{label} must not traverse a symlink or non-directory: "
            f"{current_path / component}: {exc}"
        ) from exc
    if not stat.S_ISDIR(os.fstat(child_fd).st_mode):  # pragma: no cover
        os.close(child_fd)
        raise ArtifactPathError(f"{label} component is not a directory")
    return child_fd


def _walk_directory_fd(
    start_fd: int,
    start_path: Path,
    components: Iterable[str],
    *,
    create: bool,
    label: str,
) -> int:
    current_fd = start_fd
    current_path = start_path
    try:
        for raw_component in components:
            component = safe_component(raw_component, label=f"{label} component")
            child_fd = _open_child_directory(
                current_fd,
                component,
                current_path=current_path,
                create=create,
                label=label,
            )
            os.close(current_fd)
            current_fd = child_fd
            current_path = current_path / component
            _after_open_directory_component(current_path, current_fd)
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def _open_absolute_directory_fd(
    path: os.PathLike[str] | str,
    *,
    create: bool,
    label: str,
) -> tuple[Path, int]:
    target = _lexical_absolute(path)
    anchor = Path(target.anchor)
    try:
        anchor_fd = os.open(anchor, _DIRECTORY_FLAGS)
    except OSError as exc:  # pragma: no cover
        raise ArtifactPathError(f"cannot open filesystem anchor for {label}: {exc}") from exc
    parts = target.parts[1:] if target.anchor else target.parts
    descriptor = _walk_directory_fd(
        anchor_fd,
        anchor,
        parts,
        create=create,
        label=label,
    )
    return target, descriptor


def _open_directory_fd(
    path: os.PathLike[str] | str,
    *,
    create: bool,
    label: str,
    root: os.PathLike[str] | str | None = None,
) -> tuple[Path, int]:
    target = _lexical_absolute(path)
    if root is None:
        return _open_absolute_directory_fd(target, create=create, label=label)
    root_path = _lexical_absolute(root)
    if not target.is_relative_to(root_path):
        raise ArtifactPathError(f"{label} escapes its authorized root: {target}")
    _, root_fd = _open_absolute_directory_fd(
        root_path,
        create=create,
        label=f"{label} authorized root",
    )
    relative = target.relative_to(root_path)
    descriptor = _walk_directory_fd(
        root_fd,
        root_path,
        relative.parts,
        create=create,
        label=label,
    )
    return target, descriptor


def _open_parent_fd(
    path: os.PathLike[str] | str,
    *,
    create: bool,
    label: str,
    root: os.PathLike[str] | str | None = None,
) -> tuple[Path, int]:
    candidate = _lexical_absolute(path)
    if candidate == Path(candidate.anchor):
        raise ArtifactPathError(f"{label} must name a file: {candidate}")
    safe_component(candidate.name, label=f"{label} filename")
    root_path = _lexical_absolute(root) if root is not None else None
    if root_path is not None and not candidate.is_relative_to(root_path):
        raise ArtifactPathError(f"{label} escapes its authorized root: {candidate}")
    _, parent_fd = _open_directory_fd(
        candidate.parent,
        create=create,
        label=f"{label} parent",
        root=root_path,
    )
    return candidate, parent_fd


def _validate_existing_prefix(path: Path, *, label: str) -> None:
    anchor = Path(path.anchor)
    current_fd = os.open(anchor, _DIRECTORY_FLAGS)
    current_path = anchor
    try:
        parts = path.parts[1:] if path.anchor else path.parts
        for index, component in enumerate(parts):
            try:
                entry = os.stat(component, dir_fd=current_fd, follow_symlinks=False)
            except FileNotFoundError:
                return
            if stat.S_ISLNK(entry.st_mode):
                raise ArtifactPathError(
                    f"{label} must not traverse a symlink: {current_path / component}"
                )
            if index == len(parts) - 1:
                return
            if not stat.S_ISDIR(entry.st_mode):
                raise ArtifactPathError(
                    f"{label} has a non-directory ancestor: {current_path / component}"
                )
            child_fd = _open_child_directory(
                current_fd,
                component,
                current_path=current_path,
                create=False,
                label=label,
            )
            os.close(current_fd)
            current_fd = child_fd
            current_path = current_path / component
            _after_open_directory_component(current_path, current_fd)
    finally:
        os.close(current_fd)


def absolute_no_symlinks(
    path: os.PathLike[str] | str,
    *,
    label: str,
) -> Path:
    """Return an absolute lexical path after descriptor-walking existing parts."""

    candidate = _lexical_absolute(path)
    _validate_existing_prefix(candidate, label=label)
    return candidate


def require_directory(path: os.PathLike[str] | str, *, label: str) -> Path:
    candidate, descriptor = _open_directory_fd(path, create=False, label=label)
    os.close(descriptor)
    return candidate


def safe_write_path(
    path: os.PathLike[str] | str,
    *,
    label: str,
    root: os.PathLike[str] | str | None = None,
) -> Path:
    """Return a lexical destination contained beneath an optional root."""

    candidate = _lexical_absolute(path)
    if candidate == Path(candidate.anchor):
        raise ArtifactPathError(f"{label} must name a file: {candidate}")
    safe_component(candidate.name, label=f"{label} filename")
    if root is not None:
        safe_root = _lexical_absolute(root)
        if not candidate.is_relative_to(safe_root):
            raise ArtifactPathError(f"{label} escapes its root: {candidate}")
    return candidate


def durable_mkdir(path: os.PathLike[str] | str, *, label: str) -> Path:
    """Create components through pinned dirfds and fsync each parent entry."""

    target, descriptor = _open_directory_fd(path, create=True, label=label)
    os.close(descriptor)
    return target


@contextmanager
def open_regular_file(
    path: os.PathLike[str] | str,
    *,
    flags: int,
    fdopen_mode: str,
    label: str,
    root: os.PathLike[str] | str | None = None,
    create: bool = False,
    create_parents: bool = False,
    mode: int = 0o600,
    encoding: str | None = None,
) -> Iterator[tuple[Any, bool]]:
    """Open one regular file through a pinned parent dirfd."""

    candidate, parent_fd = _open_parent_fd(
        path,
        create=create_parents,
        label=label,
        root=root,
    )
    created = False
    descriptor: int | None = None
    try:
        if create:
            try:
                descriptor = os.open(
                    candidate.name,
                    flags | os.O_CREAT | os.O_EXCL | _FILE_NOFOLLOW_FLAGS,
                    mode,
                    dir_fd=parent_fd,
                )
                created = True
            except FileExistsError:
                descriptor = os.open(
                    candidate.name,
                    flags | _FILE_NOFOLLOW_FLAGS,
                    dir_fd=parent_fd,
                )
        else:
            descriptor = os.open(
                candidate.name,
                flags | _FILE_NOFOLLOW_FLAGS,
                dir_fd=parent_fd,
            )
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ArtifactPathError(
                f"{label} must be a regular non-symlink file: {candidate}"
            )
        if created:
            os.fsync(descriptor)
            os.fsync(parent_fd)
        open_kwargs: dict[str, Any] = {}
        if encoding is not None:
            open_kwargs["encoding"] = encoding
        with os.fdopen(descriptor, fdopen_mode, **open_kwargs) as handle:
            descriptor = None
            yield handle, created
        if created:
            os.fsync(parent_fd)
    except ArtifactPathError:
        raise
    except OSError as exc:
        raise ArtifactPathError(f"cannot safely open {label} {candidate}: {exc}") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)


def read_bytes_nofollow(
    path: os.PathLike[str] | str,
    *,
    label: str,
    root: os.PathLike[str] | str | None = None,
) -> bytes:
    with open_regular_file(
        path,
        flags=os.O_RDONLY,
        fdopen_mode="rb",
        label=label,
        root=root,
    ) as (handle, _):
        return handle.read()


def atomic_write_bytes(
    path: os.PathLike[str] | str,
    payload: bytes,
    *,
    label: str,
    mode: int = 0o644,
    root: os.PathLike[str] | str | None = None,
) -> Path:
    """Publish bytes using only a pinned authorized parent directory fd."""

    if not isinstance(payload, bytes):
        raise TypeError("atomic_write_bytes payload must be bytes")
    if type(mode) is not int or mode < 0:
        raise TypeError("atomic_write_bytes mode must be an integer")
    destination = safe_write_path(path, label=label, root=root)
    destination, parent_fd = _open_parent_fd(
        destination,
        create=True,
        label=label,
        root=root,
    )
    temporary_name = f".{destination.name}.{uuid.uuid4().hex}.tmp"
    temporary_fd: int | None = None
    try:
        try:
            existing = os.stat(
                destination.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            existing = None
        if existing is not None and not stat.S_ISREG(existing.st_mode):
            raise ArtifactPathError(
                f"{label} must be a regular non-symlink file: {destination}"
            )
        temporary_fd = os.open(
            temporary_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FILE_NOFOLLOW_FLAGS,
            mode,
            dir_fd=parent_fd,
        )
        with os.fdopen(temporary_fd, "wb") as handle:
            temporary_fd = None
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            before_publish = os.stat(
                destination.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            before_publish = None
        if before_publish is not None and not stat.S_ISREG(before_publish.st_mode):
            raise ArtifactPathError(
                f"{label} must be a regular non-symlink file: {destination}"
            )
        os.replace(
            temporary_name,
            destination.name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
        os.fsync(parent_fd)
    finally:
        if temporary_fd is not None:
            os.close(temporary_fd)
        try:
            os.unlink(temporary_name, dir_fd=parent_fd)
        except FileNotFoundError:
            pass
        os.close(parent_fd)
    return destination
