# SPDX-License-Identifier: Apache-2.0
"""OCI source provenance label helper for `spark-nemochonk`."""

from __future__ import annotations

PREFIX = "local.spark-nemochonk."


def key(labels: dict[str, str], field: str) -> str:
    return PREFIX + field


def get(labels: dict[str, str], field: str) -> str | None:
    return labels.get(PREFIX + field)
