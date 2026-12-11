"""Test-time injection of Dynamics Grounding rules for the WebArena task agent.

Enabled with ``USE_ENV_DYNAMICS=true``; ``ENV_DYNAMICS_PATH`` points to a rules
file keyed by site (for example ``env_dynamics/<run>/all_env_dynamics_cleaned.json``).
"""

import os
from typing import Iterable, Optional

from gtta import dg

# Site name in the rules file -> environment variable holding the site's URL.
SITE_ENV_VARS = {
    "shopping": "WA_SHOPPING",
    "shopping_admin": "WA_SHOPPING_ADMIN",
    "reddit": "WA_REDDIT",
    "gitlab": "WA_GITLAB",
    "map": "WA_MAP",
}


def _normalize(url: str) -> str:
    return url.split("://", 1)[-1].rstrip("/")


def site_of_url(url: str, site_urls: Optional[dict] = None) -> Optional[str]:
    """The site whose base URL is the longest prefix of ``url``, or ``None``."""
    if site_urls is None:
        site_urls = {site: os.getenv(var, "") for site, var in SITE_ENV_VARS.items()}
    url = _normalize(url)
    best, best_len = None, 0
    for site, base in site_urls.items():
        base = _normalize(base) if base else ""
        if base and url.startswith(base) and len(base) > best_len:
            best, best_len = site, len(base)
    return best


class EnvDynamicsInjector:
    """Selects the rules of the sites visited so far in an episode and renders them."""

    def __init__(self, path: Optional[str] = None, site_urls: Optional[dict] = None):
        path = path or os.environ.get("ENV_DYNAMICS_PATH")
        if not path:
            raise ValueError("USE_ENV_DYNAMICS=true needs ENV_DYNAMICS_PATH to point to a rules file")
        self.dynamics = dg.load(path)
        self.site_urls = site_urls
        self.sites: list[str] = []

    def reset(self) -> None:
        self.sites = []

    def observe_urls(self, urls: Iterable[str]) -> None:
        for url in urls:
            site = site_of_url(url, self.site_urls) if url else None
            if site and site in self.dynamics and site not in self.sites:
                self.sites.append(site)

    def render(self, obs: dict) -> str:
        """Rules for every site seen so far; all rules if no known site was seen yet."""
        urls = list(obs.get("open_pages_urls") or [])
        if obs.get("url"):
            urls.append(obs["url"])
        self.observe_urls(urls)
        return dg.render(self.dynamics, envs=self.sites or None, style="webarena")
