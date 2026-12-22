"""The pages: every command, option, link and path that a page names exists."""
import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
SCRIPTS = dict(re.findall(r'^(\w+) = "([\w.]+):main"$', (ROOT / "pyproject.toml").read_text(), re.M))
RUN = re.compile(r"uv run (python -m )?([\w.]+)([^`\n]*)")
LINK = re.compile(r"\]\(([^)\s]+)\)")
PATH = re.compile(r"`((?:src|tools|configs|tests|docs)/[\w./-]+)`")


def commands(page):
    """(name, module or None, options) of every `uv run` line of a page, without pytest and python itself."""
    for name_or_module, rest in [(m.group(2), m.group(3)) for m in RUN.finditer(page.read_text())]:
        if name_or_module in ("pytest", "python"):
            continue
        yield name_or_module, re.findall(r"(?<!\w)--[\w-]+", rest)


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_entry_point_exists(name):
    assert callable(getattr(importlib.import_module(SCRIPTS[name]), "main"))


def test_entry_points_are_the_scripts_of_the_pages():
    named = {name for page in PAGES for name, _ in commands(page) if "." not in name}
    assert named <= set(SCRIPTS), sorted(named - set(SCRIPTS))
    assert {"train", "infer", "score", "references", "lambda_f", "voronoi_volumes", "matviz3d_volume", "solver_states"} <= named


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_options_of_every_command_exist(page, capsys):
    for name, options in commands(page):
        module = importlib.import_module(name if "." in name else SCRIPTS[name].partition(":")[0])
        with pytest.raises(SystemExit) as stop:
            module.main(["--help"])
        assert stop.value.code == 0
        shown = capsys.readouterr().out
        assert not [o for o in options if o not in shown], (page.name, name, options)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_and_paths_resolve(page):
    text = page.read_text()
    for target in LINK.findall(text):
        if not target.startswith(("http", "#")):
            assert (page.parent / target.split("#")[0]).exists(), (page.name, target)
    for path in PATH.findall(text):
        if "<" not in path and "*" not in path:
            assert (ROOT / path).exists(), (page.name, path)


def test_configurations_have_a_header_and_the_two_final_models_are_there():
    for path in sorted((ROOT / "configs" / "train").glob("*.yaml")):
        assert path.read_text().startswith("#"), path.name
    assert {p.stem for p in (ROOT / "configs" / "infer").glob("*.yaml")} == {"copper", "zener-8"}
