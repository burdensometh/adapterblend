"""Tenant ownership for composition publishing, binding, and archival.

A tenant is the ownership boundary inside which a composition name is
resolved. Requests that do not declare a tenant belong to
:data:`DEFAULT_TENANT`, which keeps every pre-multi-tenancy call working
unchanged.
"""

from __future__ import annotations

from adapterblend.runtime.errors import ValidationError

DEFAULT_TENANT = "default"


def normalize_tenant(tenant: str | None) -> str:
    """Return a validated tenant identifier, falling back to the default."""
    if tenant is None:
        return DEFAULT_TENANT
    if not isinstance(tenant, str) or not tenant or tenant.strip() != tenant:
        raise ValidationError("tenant must be a non-empty, trimmed string")
    return tenant
