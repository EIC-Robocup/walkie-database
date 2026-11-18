"""The package keeps the import rules in pyproject.toml's [tool.importlinter] section.

import-linter runs in this process through its Python API, so the check needs no
lint-imports executable and works in any environment that has the package. It builds
its graph from the walkie_database that the import system finds, which PYTHONPATH can
point at another checkout, so the first test pins it to this tree.
"""

import ast
import importlib.util
import re
import tomllib
from pathlib import Path

import grimp
from importlinter import api  # noqa: F401  Importing it configures import-linter's adapters.
from importlinter.application import output, use_cases

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PYPROJECT = ROOT / "pyproject.toml"

# The modules that talk to ROS: the node and its adapters.
ROS_ADAPTERS = {"node", "ros.messages", "ros.vision_input", "ros.frames", "ros.markers"}
# The external packages that count as ROS: the client library, TF, the generated
# interfaces and their messages.
ROS_PREFIXES = ("rcl", "ros", "tf2", "builtin_interfaces")
ROS_SUFFIXES = ("_msgs", "_srvs", "_interfaces")


def lint(config: Path) -> tuple[bool, str]:
    """Check every contract in config; return whether all were kept, and the report."""
    with output.console.capture() as captured:
        kept = use_cases.lint_imports(str(config), cache_dir=None, no_logo=True)
    return kept, captured.get()


def contract(contract_id: str) -> dict:
    contracts = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["importlinter"]["contracts"]
    (found,) = [entry for entry in contracts if entry["id"] == contract_id]
    return found


def test_the_contracts_check_this_tree():
    spec = importlib.util.find_spec("walkie_database")
    assert spec is not None and spec.origin is not None
    assert Path(spec.origin).is_relative_to(SRC)


def test_the_import_contracts_hold():
    kept, report = lint(PYPROJECT)
    assert kept, report


def test_the_ros_contract_names_every_module_but_the_adapters():
    # The contract sets as_packages = false, so naming a subpackage covers only its
    # __init__: every module at every depth must be listed on its own.
    graph = grimp.build_graph("walkie_database", cache_dir=None)
    modules = {
        module
        for module in graph.find_descendants("walkie_database")
        if module.removeprefix("walkie_database.") not in ROS_ADAPTERS
    }
    assert set(contract("ros-stays-in-the-adapters")["source_modules"]) == modules | {"walkie_database"}


def test_the_layers_contract_names_every_top_level_module_once():
    # A layer covers its subpackage's modules, so the contract names only the modules and
    # subpackages at the package top. One left out would be in no layer, free to import
    # anything; the package's own __init__ is not a layer.
    graph = grimp.build_graph("walkie_database", cache_dir=None)
    top_level = {module.removeprefix("walkie_database.") for module in graph.find_children("walkie_database")}
    layers_contract = contract("layers-point-down")
    named = [name.strip() for layer in layers_contract["layers"] for name in re.split(r"[|:]", layer)]
    assert layers_contract["containers"] == ["walkie_database"]
    # Two checks, so that each failure names the module at fault.
    repeated = sorted({name for name in named if named.count(name) > 1})
    assert not repeated, f"named in more than one layer: {repeated}"
    assert set(named) == top_level


def test_the_ros_contract_forbids_every_ros_package_the_code_imports():
    graph = grimp.build_graph("walkie_database", include_external_packages=True, cache_dir=None)
    ros = {
        module
        for module in graph.modules
        if not module.startswith("walkie_database.")
        and module != "walkie_database"
        and (module.startswith(ROS_PREFIXES) or module.endswith(ROS_SUFFIXES))
    }
    assert "rclpy" in ros
    assert ros <= set(contract("ros-stays-in-the-adapters")["forbidden_modules"])


def test_every_package_init_holds_at_most_a_docstring():
    # Python runs a package's __init__ before any module in it, and the contracts on a
    # module do not cover its parents' inits: a re-export there would make every import
    # of, say, object_memory.fusion load the store and sqlite3 with all contracts kept.
    inits = sorted((SRC / "walkie_database").rglob("__init__.py"))
    assert len(inits) > 1
    for init in inits:
        body = ast.parse(init.read_text(encoding="utf-8"), filename=str(init)).body
        docstring_only = (
            len(body) == 1
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        )
        assert body == [] or docstring_only, f"{init.relative_to(ROOT)} holds more than a docstring"


def test_a_broken_contract_fails_with_the_chain(tmp_path, monkeypatch):
    package = tmp_path / "contract_probe"
    package.mkdir()
    (package / "__init__.py").write_text("from contract_probe import inner\n")
    (package / "inner.py").write_text("")
    config = tmp_path / "pyproject.toml"
    config.write_text(
        "[tool.importlinter]\n"
        'root_package = "contract_probe"\n'
        "[[tool.importlinter.contracts]]\n"
        'name = "The probe init stays empty"\n'
        'type = "forbidden"\n'
        "as_packages = false\n"
        "allow_indirect_imports = true\n"
        'source_modules = ["contract_probe"]\n'
        'forbidden_modules = ["contract_probe.**"]\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    kept, report = lint(config)

    assert not kept
    assert "contract_probe -> contract_probe.inner" in report
