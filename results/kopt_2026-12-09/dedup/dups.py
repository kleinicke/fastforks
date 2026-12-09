"""Near-duplicate functions across files in src/fastforks: AST dump with names/docstrings stripped, grouped by hash."""
import ast, collections, hashlib, sys
from pathlib import Path

root = Path(sys.argv[1])
SKIP = ("shared/bn_fold.py", "/net/", "fold_core")


class Norm(ast.NodeTransformer):
    def visit_Name(self, n):
        return ast.copy_location(ast.Name(id="_", ctx=n.ctx), n)

    def visit_arg(self, n):
        n.arg = "_"; n.annotation = None
        return n

    def visit_Constant(self, n):
        return ast.copy_location(ast.Constant(value="S" if isinstance(n.value, str) else n.value), n)


groups = collections.defaultdict(list)
for f in root.rglob("*.py"):
    rel = str(f.relative_to(root))
    if any(s in rel for s in SKIP):
        continue
    try:
        tree = ast.parse(f.read_text())
    except SyntaxError:
        continue
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            body = node.body[1:] if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) else node.body
            n = sum(1 for _ in ast.walk(ast.Module(body=body, type_ignores=[])))
            if n < 40:
                continue
            d = ast.dump(Norm().visit(ast.Module(body=[ast.parse(ast.unparse(b)).body[0] for b in body], type_ignores=[])))
            groups[hashlib.md5(d.encode()).hexdigest()].append((n, rel, node.name, node.lineno, node.end_lineno - node.lineno + 1))
rows = []
for k, v in groups.items():
    files = {r[1] for r in v}
    if len(files) > 1:
        rows.append((v[0][0] * (len(v) - 1), v))
for score, v in sorted(rows, reverse=True)[:60]:
    print(score, " | ".join(f"{r}:{nm}@{ln}({l}l)" for _, r, nm, ln, l in v))
