"""Ordered scan DAG over leaf positions 0..L-1.

Every node covers a contiguous interval [l, r]. A compose node has a left
child covering [l, m] and a right child covering [m+1, r] (adjacency is
validated). Nodes are stored in creation order, which is a topological
order (children are always created before parents).

``outputs`` maps a name (usually the prefix end position t) to the node id
whose summary is reported. Each output's dependency structure, unfolded
from the output node, is a tree over disjoint intervals (Lemma D1 in
PROOF_LEDGER.md), so the T1 decomposition applies to every output.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Node:
    id: int
    l: int
    r: int
    left: Optional[int] = None
    right: Optional[int] = None
    tag: str = ""

    @property
    def is_leaf(self) -> bool:
        return self.left is None


@dataclass
class ScanDAG:
    n_leaves: int
    topology: str
    nodes: List[Node] = field(default_factory=list)
    outputs: Dict[int, int] = field(default_factory=dict)

    def leaf(self, pos: int, tag: str = "leaf") -> int:
        nid = len(self.nodes)
        self.nodes.append(Node(nid, pos, pos, tag=tag))
        return nid

    def compose(self, left: int, right: int, tag: str = "") -> int:
        L, R = self.nodes[left], self.nodes[right]
        if L.r + 1 != R.l:
            raise ValueError(f"non-adjacent compose [{L.l},{L.r}] o [{R.l},{R.r}]")
        nid = len(self.nodes)
        self.nodes.append(Node(nid, L.l, R.r, left, right, tag))
        return nid

    # ------------------------------------------------------------------
    def validate(self) -> None:
        seen_leaf = set()
        for nd in self.nodes:
            if nd.is_leaf:
                if nd.l != nd.r:
                    raise ValueError("leaf with non-unit interval")
                seen_leaf.add(nd.l)
            else:
                L, R = self.nodes[nd.left], self.nodes[nd.right]
                if not (nd.left < nd.id and nd.right < nd.id):
                    raise ValueError("children must precede parent")
                if not (L.l == nd.l and R.r == nd.r and L.r + 1 == R.l):
                    raise ValueError(f"bad interval at node {nd.id}")
        if seen_leaf != set(range(self.n_leaves)):
            raise ValueError("leaves do not cover 0..L-1 exactly once")

    def depth(self, nid: int) -> int:
        nd = self.nodes[nid]
        if nd.is_leaf:
            return 0
        return 1 + max(self.depth(nd.left), self.depth(nd.right))

    def unfold(self, out_id: int):
        """Yield (node_id, list_of_right_sibling_ids) for the output tree.

        The suffix list is ordered from the node upwards: the error of node v
        reaches the output as S_v = A_{s_k} ... A_{s_1}, where s_1 is the
        right sibling closest to v and s_k the one closest to the root.
        Equivalently S_v = S_parent @ A_{parent.right} when v is a left child.
        """
        stack = [(out_id, [])]
        while stack:
            nid, sibs = stack.pop()
            yield nid, sibs
            nd = self.nodes[nid]
            if not nd.is_leaf:
                stack.append((nd.right, sibs))
                stack.append((nd.left, [nd.right] + sibs))

    def output_nodes(self, out_id: int) -> List[int]:
        return [v for v, _ in self.unfold(out_id)]

    def n_compose(self) -> int:
        return sum(1 for nd in self.nodes if not nd.is_leaf)
