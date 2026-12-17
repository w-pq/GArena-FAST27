import os
import shutil
import warnings
from collections import defaultdict
from pathlib import Path


def physical_cores(root=Path("/sys/devices/system/cpu")):
    nodes = defaultdict(dict)
    for cpu in sorted(os.sched_getaffinity(0)):
        path = root / f"cpu{cpu}"
        node = next(path.glob("node[0-9]*"), None)
        if node is None:
            return {}
        siblings = (path / "topology/thread_siblings_list").read_text().strip()
        nodes[int(node.name[4:])].setdefault(siblings, cpu)
    return {node: list(cores.values()) for node, cores in sorted(nodes.items())}


def select_cpus(nodes, threads):
    counts = dict.fromkeys(nodes, 0)
    for _ in range(threads):
        available = [n for n in nodes if counts[n] < len(nodes[n])]
        if not available:
            return {}
        counts[min(available, key=counts.get)] += 1
    return {
        n: [nodes[n][(i * len(nodes[n]) - 1) // count] for i in range(1, count + 1)]
        for n, count in counts.items() if count
    }


def window_placement(threads):
    tool = shutil.which("numactl")
    if not tool:
        warnings.warn("Figure 15: numactl unavailable, using default scheduling")
        return []
    try:
        selected = select_cpus(physical_cores(), threads)
    except (AttributeError, OSError) as exc:
        warnings.warn(f"Figure 15: cannot read CPU topology ({exc}), using default scheduling")
        return []
    if not selected:
        warnings.warn(f"Figure 15: cannot select {threads} physical cores, using default scheduling")
        return []
    cpus = ",".join(str(cpu) for group in selected.values() for cpu in group)
    nodes = ",".join(map(str, selected))
    return [tool, f"--physcpubind={cpus}", f"--interleave={nodes}"]
