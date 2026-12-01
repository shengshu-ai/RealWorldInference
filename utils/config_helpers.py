"""Small configuration helpers shared by hardware and benchmarks."""

import os
from string import Template


def expand_env_vars(value, env=None):
    if isinstance(value, str):
        return os.path.expandvars(value) if env is None else Template(value).safe_substitute(env)
    if isinstance(value, list):
        return [expand_env_vars(v, env) for v in value]
    if isinstance(value, dict):
        return {k: expand_env_vars(v, env) for k, v in value.items()}
    return value
