"""Hostname policy for the rollout, reward-scorer, and GME services of a multi-node run."""

import os
import re

SERVICE_HOST_REGEX_ENV = "MEMRSI_SERVICE_HOST_REGEX"


def is_service_host(hostname: str) -> bool:
    """Return whether a service hostname matches $MEMRSI_SERVICE_HOST_REGEX.

    Any non-empty hostname is accepted when the variable is unset. Set it (for
    example to ``gpu-\\d+-\\d+``) to require that services advertise cluster nodes.
    """
    pattern = os.environ.get(SERVICE_HOST_REGEX_ENV, "").strip() or r".+"
    return bool(hostname) and re.fullmatch(pattern, hostname) is not None
