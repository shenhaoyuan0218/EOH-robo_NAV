# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Deterministic AST-based Python-to-C++17 Header-Only Transpiler for
# zero-overhead deployment into ROS 2 Humble navigation stacks (navi_minco_bit).

import ast
from typing import Optional

_MATH_FUNC_MAP = {
    "abs": "std::abs",
    "min": "std::min",
    "max": "std::max",
    "exp": "std::exp",
    "log": "std::log",
    "log1p": "std::log1p",
    "sqrt": "std::sqrt",
    "sin": "std::sin",
    "cos": "std::cos",
    "tanh": "std::tanh",
    "atan2": "std::atan2",
    "hypot": "std::hypot",
    "clip": "std::clamp",
}


class PythonToCpp17Transpiler(ast.NodeVisitor):
    """Transpiles scalar/tuple numerical Python heuristics to C++17 inline functions."""

    def __init__(self, namespace: str = "sentry_eoh"):
        self.namespace = namespace
        self._declared_locals: set[str] = set()

    def transpile_function(
        self,
        code_string: str,
        func_name: Optional[str] = None,
        return_cpp_type: str = "double",
    ) -> str:
        tree = ast.parse(code_string)
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if not funcs:
            raise ValueError("No top-level function found to transpile.")

        rendered = []
        for fn in funcs:
            if func_name is not None and fn.name != func_name:
                continue
            rendered.append(self._emit_function(fn, return_cpp_type))

        body = "\n\n".join(rendered)
        return (
            "#pragma once\n"
            "#include <algorithm>\n"
            "#include <array>\n"
            "#include <cmath>\n\n"
            f"namespace {self.namespace} {{\n\n"
            f"{body}\n\n"
            f"}}  // namespace {self.namespace}\n"
        )

    def _emit_function(
        self, fn: ast.FunctionDef, return_cpp_type: str
    ) -> str:
        arg_names = {arg.arg for arg in fn.args.args}
        assigned_names: list[str] = []
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if (
                        isinstance(tgt, ast.Name)
                        and tgt.id not in arg_names
                        and tgt.id not in assigned_names
                    ):
                        assigned_names.append(tgt.id)

        self._declared_locals = set(arg_names) | set(assigned_names)
        args_cpp = ", ".join(f"double {arg.arg}" for arg in fn.args.args)
        lines = [f"inline {return_cpp_type} {fn.name}({args_cpp}) noexcept {{"]
        for local_var in assigned_names:
            lines.append(f"  double {local_var} = 0.0;")
        for stmt in fn.body:
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue  # skip docstring
            emitted = self._emit_stmt(stmt, indent=2)
            if emitted:
                lines.append(emitted)
        lines.append("}")
        return "\n".join(lines)

    def _emit_stmt(self, stmt: ast.stmt, indent: int) -> str:
        pad = " " * indent
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Name):
                expr_cpp = self._emit_expr(stmt.value)
                if target.id in self._declared_locals:
                    return f"{pad}{target.id} = {expr_cpp};"
                self._declared_locals.add(target.id)
                return f"{pad}double {target.id} = {expr_cpp};"
        if isinstance(stmt, ast.AugAssign) and isinstance(
            stmt.target, ast.Name
        ):
            op = self._binop_symbol(stmt.op)
            expr_cpp = self._emit_expr(stmt.value)
            return f"{pad}{stmt.target.id} {op}= {expr_cpp};"
        if isinstance(stmt, ast.Return):
            if isinstance(stmt.value, ast.Tuple):
                elems = ", ".join(
                    self._emit_expr(el) for el in stmt.value.elts
                )
                return f"{pad}return {{{elems}}};"
            return f"{pad}return {self._emit_expr(stmt.value)};"
        if isinstance(stmt, ast.If):
            cond = self._emit_expr(stmt.test)
            out = [f"{pad}if ({cond}) {{"]
            for sub in stmt.body:
                s = self._emit_stmt(sub, indent + 2)
                if s:
                    out.append(s)
            if stmt.orelse:
                out.append(f"{pad}}} else {{")
                for sub in stmt.orelse:
                    s = self._emit_stmt(sub, indent + 2)
                    if s:
                        out.append(s)
            out.append(f"{pad}}}")
            return "\n".join(out)
        raise NotImplementedError(
            f"Unsupported statement in C++17 subset transpiler: {type(stmt).__name__}"
        )

    def _binop_symbol(self, op) -> str:
        table = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
        }
        for cls, sym in table.items():
            if isinstance(op, cls):
                return sym
        raise NotImplementedError(f"Unsupported operator {type(op).__name__}")

    def _emit_expr(self, expr: ast.AST) -> str:
        if isinstance(expr, ast.Constant):
            if isinstance(expr.value, bool):
                return "1.0" if expr.value else "0.0"
            val = float(expr.value)
            return repr(val)
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.UnaryOp):
            operand = self._emit_expr(expr.operand)
            if isinstance(expr.op, ast.USub):
                return f"(-{operand})"
            if isinstance(expr.op, ast.UAdd):
                return f"(+{operand})"
            if isinstance(expr.op, ast.Not):
                return f"(!({operand}))"
        if isinstance(expr, ast.BinOp):
            left = self._emit_expr(expr.left)
            right = self._emit_expr(expr.right)
            if isinstance(expr.op, ast.Pow):
                return f"std::pow({left}, {right})"
            sym = self._binop_symbol(expr.op)
            return f"({left} {sym} {right})"
        if isinstance(expr, ast.Compare) and len(expr.ops) == 1:
            left = self._emit_expr(expr.left)
            right = self._emit_expr(expr.comparators[0])
            cmp_map = {
                ast.Lt: "<",
                ast.LtE: "<=",
                ast.Gt: ">",
                ast.GtE: ">=",
                ast.Eq: "==",
                ast.NotEq: "!=",
            }
            sym = cmp_map[type(expr.ops[0])]
            return f"({left} {sym} {right})"
        if isinstance(expr, ast.BoolOp):
            sym = " && " if isinstance(expr.op, ast.And) else " || "
            return "(" + sym.join(self._emit_expr(v) for v in expr.values) + ")"
        if isinstance(expr, ast.IfExp):
            cond = self._emit_expr(expr.test)
            body = self._emit_expr(expr.body)
            orelse = self._emit_expr(expr.orelse)
            return f"({cond} ? {body} : {orelse})"
        if isinstance(expr, ast.Call):
            fn_name = self._resolve_callee(expr.func)
            args = [self._emit_expr(a) for a in expr.args]
            if fn_name == "float" and len(args) == 1:
                return f"static_cast<double>({args[0]})"
            cpp_fn = _MATH_FUNC_MAP.get(fn_name, fn_name)
            if cpp_fn in ("std::min", "std::max") and len(args) == 2:
                return f"{cpp_fn}<double>({args[0]}, {args[1]})"
            if cpp_fn == "std::clamp" and len(args) == 3:
                return f"std::clamp<double>({args[0]}, {args[1]}, {args[2]})"
            return f"{cpp_fn}({', '.join(args)})"
        raise NotImplementedError(
            f"Unsupported expression in C++17 subset transpiler: {type(expr).__name__}"
        )

    def _resolve_callee(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return node.attr
        raise NotImplementedError(f"Unsupported callee {type(node).__name__}")
