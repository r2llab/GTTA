"""The WebArena task agent's rule injection (WebArena/src/agent/env_dynamics.py)."""

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MODULE = REPO / "WebArena" / "src" / "agent" / "env_dynamics.py"
RULES = REPO / "WebArena" / "env_dynamics" / "env_dynamics_webarena_gpt4.1_v1" / "all_env_dynamics_cleaned.json"

SITE_URLS = {
    "shopping": "http://host:8082",
    "shopping_admin": "http://host:8083/admin",
    "reddit": "http://host:8080/",
    "gitlab": "http://host:9001",
    "map": "",
}


@pytest.fixture(scope="module")
def mod():
    # Loaded by path: importing the ``agent`` package would pull in AgentLab.
    spec = importlib.util.spec_from_file_location("wa_env_dynamics", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_site_of_url(mod):
    assert mod.site_of_url("http://host:8082/cart", SITE_URLS) == "shopping"
    assert mod.site_of_url("http://host:8083/admin/sales", SITE_URLS) == "shopping_admin"
    assert mod.site_of_url("http://host:8080", SITE_URLS) == "reddit"
    assert mod.site_of_url("http://elsewhere:80/", SITE_URLS) is None
    assert mod.site_of_url("http://host:443/", SITE_URLS) is None  # unset site URL never matches


def test_site_urls_come_from_environment(mod, monkeypatch):
    monkeypatch.setenv("WA_GITLAB", "http://git:9001")
    assert mod.site_of_url("http://git:9001/explore") == "gitlab"


def test_injector_selects_visited_sites(mod):
    injector = mod.EnvDynamicsInjector(str(RULES), SITE_URLS)
    counts = {site: len(rules) for site, rules in injector.dynamics.items()}

    everything = injector.render({"url": "http://homepage:80"})
    assert len(everything.splitlines()) == sum(counts.values())  # no known site yet: all rules

    text = injector.render({"url": "http://host:8080/f/books", "open_pages_urls": ["http://host:8080/"]})
    lines = text.splitlines()
    assert len(lines) == counts["reddit"]
    assert set(json.loads(lines[0])) == {"initial_state", "action", "environmental_dynamics"}

    text = injector.render({"url": "http://host:9001/dashboard"})
    assert len(text.splitlines()) == counts["reddit"] + counts["gitlab"]  # multi-site: union

    injector.reset()
    assert len(injector.render({"url": "http://host:8082/"}).splitlines()) == counts["shopping"]


def test_injector_needs_a_path(mod, monkeypatch):
    monkeypatch.delenv("ENV_DYNAMICS_PATH", raising=False)
    with pytest.raises(ValueError):
        mod.EnvDynamicsInjector()
