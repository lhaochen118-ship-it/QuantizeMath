"""Enumerate, for every output of a scan DAG, the nodes and leaves it
depends on, and check that the dependency structure is a tree over
disjoint intervals covering exactly [0, t] (Lemma D1)."""
from .scan_dag import ScanDAG


def output_dependencies(dag: ScanDAG):
    deps = {}
    for t, out in dag.outputs.items():
        nodes = dag.output_nodes(out)
        leaves = sorted(dag.nodes[v].l for v in nodes if dag.nodes[v].is_leaf)
        deps[t] = {"nodes": nodes, "leaves": leaves}
    return deps


def check_tree_property(dag: ScanDAG) -> None:
    for t, out in dag.outputs.items():
        nodes = dag.output_nodes(out)
        if len(set(nodes)) != len(nodes):
            raise AssertionError(f"output {t}: node repeated in unfolding")
        o = dag.nodes[out]
        if o.l != 0 or o.r != t:
            raise AssertionError(f"output {t} covers [{o.l},{o.r}]")
        leaves = sorted(dag.nodes[v].l for v in nodes if dag.nodes[v].is_leaf)
        if leaves != list(range(0, t + 1)):
            raise AssertionError(f"output {t}: leaves {leaves}")
