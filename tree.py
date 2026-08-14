"""
Tree data structure for the Creative Writing ToT.

The paper's ToT for this task has exactly 2 thought steps.

    depth 0: root
    depth 1: candidate WRITING PLAN
    depth 2: candidate PASSAGE

At each depth the paper keeps breadth limit b=1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import logging


@dataclass
class Node:
    id: str
    parent: Optional["Node"]
    depth: int
    kind: str
    text: str
    votes: int = 0
    children: list = field(default_factory=list)


def make_root() -> Node:
    """
    Create the root node of the Tree of Thoughts.

    The root represents the starting state of the search.
    """

    logger = logging.getLogger("ToT")

    root = Node(
        id="root",
        parent=None,
        depth=0,
        kind="root",
        text=""
    )

    logger.info(
        "ToT root node created"
    )

    return root