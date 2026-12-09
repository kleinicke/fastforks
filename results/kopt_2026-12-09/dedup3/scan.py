"""Groups of top-level functions / methods with identical AST bodies (docstrings and own name dropped) across files."""
import ast
import collections
import pathlib
import sys

root = pathlib.Path("src/fastforks")
groups = collections.defaultdict(list)
for f in root.rglob("*.py"):
    if "/net/" in str(f) or "/mlx" in str(f):
        continue
    try:
        tree = ast.parse(f.read_text())
    except SyntaxError:
        continue
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body[1:] if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) else node.body
            n = sum(len(ast.unparse(b).splitlines()) for b in body)
            if n < int(sys.argv[1]):
                continue
            key = ast.dump(ast.Module(body=body, type_ignores=[])) + ast.dump(node.args)
            groups[key].append((str(f.relative_to(root)), node.name, node.lineno, n))
out = []
for v in groups.values():
    if len({x[0] for x in v}) > 1:
        out.append((v[0][3] * (len(v) - 1), v))
for score, v in sorted(out, reverse=True)[:40]:
    print(score, " | ".join(f"{a}:{c} {b}" for a, b, c, _ in v))
