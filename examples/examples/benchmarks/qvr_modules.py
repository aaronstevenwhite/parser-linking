"""Read the recording and simulation programs from each client's lockfile."""

from pathlib import Path

from quivers.packages.workspace import Workspace
from quivers.qiec import QiecModule

CLIENTS = Path(__file__).resolve().parents[2]


def load_example(source: Path) -> QiecModule:
    """Load a checked model against the packages pinned for its client.

    Parameters
    ----------
    source : Path
        A literate QVR module under the ``src`` directory of one client in
        the workspace's ``examples`` directory.

    Returns
    -------
    QiecModule
        The checked module for the tensor or reference runtime.

    Raises
    ------
    ValueError
        If the file does not belong to a client's sources or contains no
        executable module.
    """
    resolved = source.resolve()
    if not resolved.is_relative_to(CLIENTS):
        raise ValueError(f"{source} is not under the clients in {CLIENTS}.")
    client = CLIENTS / resolved.relative_to(CLIENTS).parts[0]
    sources = client / "src"
    if not resolved.is_relative_to(sources):
        raise ValueError(f"{source} is not under the sources of {client.name}.")
    relative = resolved.relative_to(sources)
    module = ".".join((*relative.parts[:-1], relative.name.removesuffix(".qvr.md")))
    project = Workspace(client)
    resolution = project.locked_build(project.require_lock())
    checked = project.build_module(module, resolution).qiec
    if not isinstance(checked, QiecModule):
        raise ValueError(f"Example {module!r} has no executable QVR module.")
    return checked
