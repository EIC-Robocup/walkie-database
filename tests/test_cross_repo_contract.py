"""Values other repositories depend on, checked from this repository alone.

tests/test_interfaces.py pins every type hash and checks that the imported
walkie-vision clone is at the pin. These tests add the rest of what the local
pair gate checked that one repository can check (ADR-0030): names and log lines
that other repositories wait for, and values that must agree with the pinned
walkie-vision source. walkie-vision is read from its clone with ast and never
imported, so nothing here runs its code.
"""

import ast
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from ament_index_python.packages import get_package_share_directory
from memory_helpers import memory_store
from seed_helpers import map_id_of, write_map_folder

import walkie_database
from walkie_database.ros.vision_input import COLOR_SHARES

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src" / "walkie_database"
VISION_CLONE = REPO / "ros2_ws" / "src" / "walkie-vision"
MISSING_CLONE = (
    "ros2_ws/src/walkie-vision is not imported: run `pixi run import-interfaces` and "
    "`pixi run build-msgs` once, then run the tests again"
)
REBUILD = "Rebuild with `pixi run build-msgs`."

# walkie-agent-ros's scripts/chula-sim.sh waits for a log line that starts with this.
MEMORY_READY = "The object memory starts with"
# The logger calls whose lines a node at the default level writes to its log.
LOGGED_LEVELS = {"info", "warning", "warn", "error", "fatal"}
# The model libraries walkie-vision loads. The database node runs no model (ADR-0006).
MODEL_LIBRARIES = (
    "torch", "torchvision", "ultralytics", "onnxruntime", "open_clip", "clip", "transformers",
    "timm", "insightface", "huggingface_hub", "sentence_transformers",
)  # fmt: skip
# Run in its own process, so that sys.modules holds only what the node loaded:
# start a memory-mode node on a seeded store, as chula-sim.sh does, and stop it.
START_NODE = """\
import json, sys
import rclpy
from rclpy.parameter import Parameter
from walkie_database.node import DatabaseNode

db, folder, map_id, domain, *libraries = sys.argv[1:]
rclpy.init(domain_id=int(domain))
node = DatabaseNode(parameter_overrides=[
    Parameter("memory_enabled", value=True),
    Parameter("db_path", value=db),
    Parameter("map_folder", value=folder),
    Parameter("map_id", value=map_id),
])
node.destroy_node()
rclpy.shutdown()
print(json.dumps(sorted(set(libraries) & set(sys.modules))))
"""


def vision_clone() -> Path:
    """The imported walkie-vision clone. A missing clone fails, and never skips."""
    if not (VISION_CLONE / ".git").exists():
        pytest.fail(MISSING_CLONE, pytrace=False)
    return VISION_CLONE


def vision_package_source() -> Path:
    """The walkie_vision Python package in the clone, wherever the clone keeps it."""
    clone = vision_clone()
    found = sorted(
        init.parent
        for init in clone.rglob("walkie_vision/__init__.py")
        if not {".git", ".pixi", "build", "install"} & set(init.relative_to(clone).parts)
    )
    assert len(found) == 1, (
        f"walkie-vision's values are read from its walkie_vision package, and {clone} holds "
        f"{len(found)} of them: {found}"
    )
    return found[0]


def module_constant(package: Path, name: str):
    """The literal value of a module-level constant defined once in *package*'s source."""
    found = []
    for path in sorted(package.rglob("*.py")):
        for statement in ast.parse(path.read_text(), filename=str(path)).body:
            if isinstance(statement, ast.Assign):
                targets = statement.targets
            elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
                targets = [statement.target]
            else:
                continue
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                found.append((path, ast.literal_eval(statement.value)))
    assert len(found) == 1, (
        f"walkie-vision's {name} is read from one literal definition, and {package} defines "
        f"it {len(found)} times: {[str(p) for p, _ in found]}"
    )
    return found[0][1]


def logged_lines_starting_with(package: Path, prefix: str) -> list[str]:
    """Where *package* passes a line that starts with *prefix* to a logger call at info or above."""

    def text(argument: ast.expr) -> str:
        if isinstance(argument, ast.JoinedStr) and argument.values:
            argument = argument.values[0]
        return argument.value if isinstance(argument, ast.Constant) and isinstance(argument.value, str) else ""

    return [
        f"{path.relative_to(package.parent)}:{call.lineno}"
        for path in sorted(package.rglob("*.py"))
        for call in ast.walk(ast.parse(path.read_text(), filename=str(path)))
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr in LOGGED_LEVELS
        and call.args
        and text(call.args[0]).startswith(prefix)
    ]


def installed_descriptions(package: str) -> dict[str, list[dict]]:
    """Each installed type description of *package*, as {"msg/Name": its type_hashes}."""
    share = Path(get_package_share_directory(package))
    return {
        f"{kind}/{path.stem}": json.loads(path.read_text())["type_hashes"]
        for kind in ("msg", "srv")
        for path in sorted((share / kind).glob("*.json"))
    }


@pytest.fixture(scope="module")
def started_node(tmp_path_factory):
    """A memory-mode node started and stopped in its own process: what it loaded, and its log."""
    tmp = tmp_path_factory.mktemp("started_node")
    folder = write_map_folder(tmp / "map")
    store = memory_store(tmp, folder)
    domain = str(random.randint(100, 200))
    ran = subprocess.run(
        [sys.executable, "-c", START_NODE, str(store), str(folder), map_id_of(folder), domain, *MODEL_LIBRARIES],
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert ran.returncode == 0, f"The memory-mode node did not start and stop:\n{ran.stdout}\n{ran.stderr}"
    *log, modules = ran.stdout.splitlines()
    return SimpleNamespace(models=json.loads(modules), log="\n".join([*log, ran.stderr]))


def test_the_node_is_named_walkie_database(node):
    assert node.get_name() == "walkie_database", (
        "walkie-agent-ros calls the node's services under /walkie_database/, so the "
        "node's name must stay walkie_database"
    )


def test_the_start_log_line_that_chula_sim_waits_for_is_still_logged(started_node):
    logged = logged_lines_starting_with(PACKAGE, MEMORY_READY)

    assert logged, (
        f"walkie-agent-ros's scripts/chula-sim.sh looks for {MEMORY_READY!r} in "
        f"{PACKAGE.relative_to(REPO)} and waits for a log line that starts with it, and no "
        f"logger call at info or above there logs a line that starts with it"
    )
    assert MEMORY_READY in started_node.log, (
        f"walkie-agent-ros's scripts/chula-sim.sh waits for a log line that starts with "
        f"{MEMORY_READY!r}, and a memory-mode node that started did not log it:\n{started_node.log}"
    )


def test_colour_shares_match_the_colour_names_of_the_pinned_walkie_vision():
    names = module_constant(vision_package_source(), "COLOR_NAMES")

    assert COLOR_SHARES == len(names), (
        f"walkie-vision sends one colour share per name in COLOR_NAMES ({len(names)} at the "
        f"pin), and the database refuses an array whose color_shares hold another number "
        f"than COLOR_SHARES ({COLOR_SHARES}). Change COLOR_SHARES only together with "
        f"walkie-vision's COLOR_NAMES, and re-pin"
    )


def test_the_imported_walkie_vision_clone_has_no_local_changes():
    git = shutil.which("git") or shutil.which("git", path="/usr/bin:/bin")

    status = subprocess.run(
        [git, "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=vision_clone(),
        text=True,
        capture_output=True,
        check=True,
    )

    assert status.stdout == "", (
        "walkie-vision's types are built from this clone, and the pins in "
        "tests/test_interfaces.py stand for walkie-vision's commit at the pin. A local "
        f"change in the clone makes them test something walkie-vision never published:\n{status.stdout}"
    )


def test_every_vision_interface_in_the_pinned_clone_is_installed():
    share = Path(get_package_share_directory("walkie_vision_msgs"))
    # --symlink-install links the installed package.xml to the source in the clone.
    source = (share / "package.xml").resolve().parent
    assert source.is_relative_to(vision_clone().resolve()), (
        f"walkie-vision's types must be built from its pinned clone in {VISION_CLONE}, and "
        f"the installed walkie_vision_msgs comes from {source}. {REBUILD}"
    )
    defined = {
        f"{kind}/{path.stem}" for kind in ("msg", "srv") for path in (source / kind).glob(f"*.{kind}")
    }

    assert defined, (
        f"walkie-vision defines its messages and services in walkie_vision_msgs, and the "
        f"clone has none in {source}. {REBUILD}"
    )
    assert set(installed_descriptions("walkie_vision_msgs")) == defined, (
        "walkie-vision defines these types, and this build must install each of them, "
        f"and only them, so that every nested hash below is checked. {REBUILD}"
    )


def test_nested_vision_types_hash_as_the_pinned_walkie_vision_describes_them():
    own = {}
    for hashes in installed_descriptions("walkie_vision_msgs").values():
        for entry in hashes:
            own.setdefault(entry["type_name"], set()).add(entry["hash_string"])
    nested = {
        (name, entry["type_name"]): entry["hash_string"]
        for name, hashes in installed_descriptions("walkie_database_msgs").items()
        for entry in hashes
        if entry["type_name"].startswith("walkie_vision_msgs/")
    }

    assert ("srv/LocalizeObjects", "walkie_vision_msgs/msg/ObjectDetectionArray") in nested, (
        "LocalizeObjects takes walkie-vision's ObjectDetectionArray, and walkie-ros and "
        "walkie-agent-ros call it with arrays built from walkie-vision's definition, so the "
        f"installed LocalizeObjects must nest it. {REBUILD}"
    )
    wrong = {where: value for where, value in nested.items() if own.get(where[1]) != {value}}
    assert wrong == {}, (
        "walkie-vision, walkie-ros and walkie-agent-ros build the vision types from "
        "walkie-vision's own definitions, so a database service that nests one with another "
        f"hash cannot reach them: {wrong}. {REBUILD}"
    )


def test_walkie_database_is_imported_from_this_worktree():
    assert Path(walkie_database.__file__).resolve().is_relative_to(PACKAGE), (
        f"walkie-agent-ros and walkie-ros run the node from the commit they pin, and these "
        f"tests must check that commit's source, not {walkie_database.__file__}"
    )


def test_a_started_node_loads_no_model_library(started_node):
    assert started_node.models == [], (
        "walkie-vision runs the models and sends the vectors (ADR-0006), and the database "
        "node shares the robot's memory and GPU with it, so it must not load a model library, "
        "neither on import nor while it starts"
    )
