# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 3 column-role classification and matrix helpers."""

from verity_builder.roles.classifier import ColumnRoleClassifier, load_manifest
from verity_builder.roles.matrix import (
    COLUMN_ROLE_ORDER,
    ERROR_TYPE_ORDER,
    RoleMatrix,
)

__all__ = [
    "COLUMN_ROLE_ORDER",
    "ERROR_TYPE_ORDER",
    "ColumnRoleClassifier",
    "RoleMatrix",
    "load_manifest",
]
