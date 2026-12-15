"""Model API keys: kept in the operating system's keychain, never in files."""

from __future__ import annotations

import os

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

SERVICE = "humtaar"
ENV_VARS = {"anthropic": "ANTHROPIC_API_KEY"}


class KeychainUnavailable(RuntimeError):
    pass


def get_key(provider: str) -> str | None:
    """The key from the keychain, else from the provider's environment variable."""
    try:
        stored = keyring.get_password(SERVICE, provider)
    except KeyringError:
        stored = None
    if stored:
        return stored
    env = ENV_VARS.get(provider)
    return os.environ.get(env) if env else None


def key_source(provider: str) -> str:
    try:
        if keyring.get_password(SERVICE, provider):
            return "keychain"
    except KeyringError:
        pass
    env = ENV_VARS.get(provider)
    if env and os.environ.get(env):
        return f"environment variable {env}"
    return "not set"


def set_key(provider: str, value: str) -> None:
    try:
        keyring.set_password(SERVICE, provider, value)
    except KeyringError as exc:
        raise KeychainUnavailable(
            "No usable keychain was found. Set the "
            f"{ENV_VARS.get(provider, 'provider')} environment variable instead."
        ) from exc


def delete_key(provider: str) -> bool:
    try:
        keyring.delete_password(SERVICE, provider)
        return True
    except PasswordDeleteError:
        return False
    except KeyringError as exc:
        raise KeychainUnavailable(str(exc)) from exc
