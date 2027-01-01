"""Read the simulation programs from this client's lockfile."""

from pathlib import Path

from quivers.packages.workspace import Workspace
from quivers.qiec import QiecModule

CLIENT = Path(__file__).resolve().parents[1]


def load_example(source: Path) -> QiecModule:
    """Load a checked model against the packages pinned for this client.

    Parameters
    ----------
    source : Path
        A literate QVR module under the client's ``src`` directory.

    Returns
    -------
    QiecModule
        The checked module for the tensor or reference runtime.

    Raises
    ------
    ValueError
        If the file is not one of the client's sources or contains no
        executable module.
    """
    sources = CLIENT / "src"
    resolved = source.resolve()
    if not resolved.is_relative_to(sources):
        raise ValueError(f"{source} is not under the sources of {CLIENT.name}.")
    relative = resolved.relative_to(sources)
    module = ".".join((*relative.parts[:-1], relative.name.removesuffix(".qvr.md")))
    project = Workspace(CLIENT)
    resolution = project.locked_build(project.require_lock())
    checked = project.build_module(module, resolution).qiec
    if not isinstance(checked, QiecModule):
        raise ValueError(f"Example {module!r} has no executable QVR module.")
    return checked
