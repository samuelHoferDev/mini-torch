import numpy as np


def _fmt(arr):
    """Kurze Darstellung: Skalare als Zahl, Arrays nur mit ihrer Form."""
    if arr is None:
        return "–"
    arr = np.asarray(arr)
    return f"{arr.item():.4g}" if arr.size == 1 else f"shape {arr.shape}"


def to_mermaid(root):
    """Gibt den Rechengraphen von `root` als Mermaid-Diagramm (Text) zurück."""
    lines = ["graph LR"]
    visited = set()

    def visit(node):
        if node in visited:
            return
        visited.add(node)

        node_id = f"n{id(node)}"
        name = f"<b>{node.label}</b><br/>" if node.label else ""
        lines.append(f'    {node_id}["{name}data: {_fmt(node.data)}<br/>grad: {_fmt(node.grad)}"]')

        if node._parents:
            op_id = f"{node_id}_op"
            lines.append(f'    {op_id}(("{node._op}"))')
            lines.append(f"    {op_id} --> {node_id}")
            for parent in node._parents:
                visit(parent)
                lines.append(f"    n{id(parent)} --> {op_id}")

    visit(root)
    return "\n".join(lines)