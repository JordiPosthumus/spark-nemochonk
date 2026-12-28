# SPDX-License-Identifier: Apache-2.0
# Vendored from christopherowen/dgx-spark-networking v0.6.0 (Copyright 2026 Christopher Owen).
"""Node maps for switchless DGX Spark fabrics: schema, validation, rendering, discovery."""

from .nodes import (
    SCHEMA_VERSION,
    SWITCHED_TRAFFIC_CLASS,
    TRANSPORTS,
    expected_peers,
    gid_subnet_problems,
    head_node,
    load,
    logical_peer_hcas,
    mesh_path_specs,
    node_by_name,
    node_by_rank,
    problems,
    subset,
)
from .render import RING_ENV, base_problems, node_environment

__all__ = [
    "RING_ENV",
    "SCHEMA_VERSION",
    "SWITCHED_TRAFFIC_CLASS",
    "TRANSPORTS",
    "base_problems",
    "expected_peers",
    "gid_subnet_problems",
    "head_node",
    "load",
    "logical_peer_hcas",
    "mesh_path_specs",
    "node_by_name",
    "node_by_rank",
    "node_environment",
    "problems",
    "subset",
]
