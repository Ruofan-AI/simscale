import ast
import hashlib
import re
import subprocess
import unittest
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PENDING = frozenset(f"simscale/{name}" for name in """
domain_randomization/events.py envs/mimic/hang_mug_on_tree_mimic_env.py envs/mimic/hang_mug_on_tree_mimic_env_cfg.py envs/mimic/yam_mimic_env.py
envs/mimic/put_charger_in_drawer_mimic_env.py envs/mimic/put_charger_in_drawer_mimic_env_cfg.py envs/mimic/put_pot_on_cooktop_mimic_env.py
envs/mimic/put_pot_on_cooktop_mimic_env_cfg.py envs/tasks/hang_mug_on_tree_manager_cfg.py envs/tasks/put_charger_in_drawer_manager.py robot/spec.py
envs/tasks/put_charger_in_drawer_manager_cfg.py envs/tasks/yam_bimanual_env.py envs/tasks/yam_bimanual_env_cfg.py envs/yam_bimanual_scene.py
evaluation/overlays.py evaluation/programs/scripted_policy.py evaluation/yam_policy_wrapper.py robot/bimanual_robot.py robot/robot.py
sysid/isaaclab.py sysid/numerics.py sysid/task_settings.py teleoperation/portal_server.py teleoperation/teleop_server.py utils/grasp.py
utils/mimic_patches.py utils/perception.py utils/physics_events.py utils/recorders.py utils/replay.py
""".split()) | {"scripts/fit_sim_gains_isaaclab.py", "scripts/launch_follower.py", "scripts/replay_data.py"}
MIMIC, NUMERICS, SETTINGS = "simscale/envs/mimic/yam_mimic_env.py", "simscale/sysid/numerics.py", "simscale/sysid/task_settings.py"
WRAPPER, WORKER = "simscale/evaluation/yam_policy_wrapper.py", "simscale/evaluation/worker.py"
NOT_WIDTHS = ((MIMIC, "PHYSX_BASE_DOF"), (NUMERICS, "DAMPING_RETRIES"))
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
WIDTHS = frozenset((6, 7, 12, 13, 14))


@dataclass(frozen=True)
class Review:
    path: str
    function: str
    expression: str
    reason: str

    def __post_init__(self):
        if not all(s.strip() for s in (self.path, self.function, self.expression, self.reason)):
            raise ValueError(f"Empty review field in {self!r}")


REVIEWS = (
    Review(WORKER, "main", "_factory(args.policy)", "policy entry point until 001.26"),
    Review(WORKER, "_factory", "importlib.import_module(module_name)", "policy until 001.26"),
    Review(WRAPPER, "create_policy", "importlib.import_module(module_name)", "model until 001.26"),
    Review(SETTINGS, "resolve_task_settings", "importlib.import_module(f'simscale.envs.tasks.{stem}_manager_cfg')",
           "stem comes from the three fixed task names"),
    Review("simscale/utils/jparse_ik.py", "jparse_pseudo_inverse", "gains[:3]", "Cartesian position gains"),
    Review("simscale/utils/jparse_ik.py", "jparse_pseudo_inverse", "gains[3:]", "Cartesian orientation gains"),
    Review("simscale/utils/replay.py", "__init__", "joints[1:]", "joint observations after the first time step"),
    Review(NUMERICS, "prepare_recording", "arrays['q'][0]", "initial position sample"),
    Review(NUMERICS, "prepare_recording", "arrays['qd'][0]", "initial velocity sample"),
    Review("simscale/sysid/isaaclab.py", "__call__", "gains[:1]", "first batch row"),
    Review(WRAPPER, "__init__", "offsets[-1]", "last time offset"),
    Review(WRAPPER, "__init__", "offsets[1:]", "remaining time offsets"),
    Review(WRAPPER, "__init__", "state_history_offsets[0]", "oldest time offset"),
    Review(MIMIC, "_compute_ik", "joint_pos_des[0]", "only environment row"),
    Review(MIMIC, "target_eef_pose_to_action_batch",
           "torch.as_tensor(r.gripper_action_dict.get(name, 0.0), device=self.device, dtype=actions.dtype).reshape(-1)[0]",
           "one requested gripper scalar"),
)


def shared(path, tracked):
    robot = re.match(r"simscale/robot/([^/]+)/", path)
    return (path.startswith(("scripts/", "simscale/")) and path.endswith(".py")
            and path != "scripts/run_yam_hardware.py" and not re.fullmatch(r"scripts/checks/check_yam_[^/]*\.py", path)
            and not (robot and f"simscale/configs/robot/{robot[1]}.yaml" in tracked))


def words(pattern):
    return re.compile(r"(?<![^\W_])(?:" + pattern + r")(?![^\W_])")


NAMES = words(r"joint[1-6]|rootJoint_arm|link_[1-6]|camera_(?:mount|frame|d405)|(?:left|right)_(?:arm|finger)"
              r"|LeftArm|RightArm|joint\[1-6\]")
CONFIG = words("cfg|config")
BODY_LOOKUP = words("body(?!_(?:cfg|config))|bodies|link_names")
BODIES = words("body_(?:pos|quat|pose|lin_vel|ang_vel|vel|state)")
COLUMNS = words("joint_(?:pos|vel|acc|effort)|arm_joint|actions?|processed_actions|state_history|q|qs|q_des|qd|gains|kp|kd")
LOADERS = frozenset(("import_module __import__ run_module _run_module_as_main run_path spec_from_file_location exec_module load_module "
                     "SourceFileLoader SourcelessFileLoader spec_from_loader exec eval resolve_name _factory create_policy").split())


def number(node, types):
    node = node.operand if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) else node
    return isinstance(node, ast.Constant) and type(node.value) in types


def string_key(key):
    return isinstance(key, ast.JoinedStr) or isinstance(getattr(key, "value", None), str)


@dataclass(frozen=True)
class Origin:
    text: str
    indices: tuple[ast.expr, ...] = ()
    fields: tuple[frozenset["Origin"], ...] = ()
    row: tuple[frozenset["Origin"], ...] = ()
    mapping: ast.Dict | None = None
    elements: frozenset["Origin"] = frozenset()
    definition: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    iterator: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    outer_tuple: ast.Tuple | None = None

    def __post_init__(self):
        if sum(map(bool, (self.fields, self.row, self.mapping, self.elements, self.definition, self.iterator))) > 1:
            raise ValueError(f"Invalid origin {self!r}")

    def bound_to(self, name):
        if self.mapping is None:
            return self
        literal = self.mapping.keys and all(isinstance(v, ast.Constant) for v in self.mapping.values)
        named = CONFIG.search(name) or BODY_LOOKUP.search(name) and not (name == "body" and literal)
        return Origin(name if named else self.text)

    def is_limit_pair(self):
        return "limits" in self.text and len(self.indices) == 2 and not any(isinstance(i, ast.Slice) for i in self.indices)

    def has_rows(self):
        return self.outer_tuple is not None and sum(isinstance(i, ast.Slice) for i in self.outer_tuple.elts) >= 2


def texts(aliases, name):
    return (origin.text for origin in aliases.get(name, ()))


def configuration(text, aliases):
    root = re.match(r"\w+", text)
    return CONFIG.search(text) or root and root[0] in aliases and all(map(CONFIG.search, texts(aliases, root[0])))


def split_index(node):
    items = []
    while isinstance(node, ast.Subscript) and not string_key(node.slice):
        items[:0] = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        node = node.value
    return node, tuple(items)


def project(sources, key):
    if string_key(key) or not sources or not any(s.fields or s.elements for s in sources):
        return None
    keys = tuple(key.elts) if isinstance(key, ast.Tuple) else (key,)
    result = frozenset(v for s in sources if s.elements or BODIES.search(s.text) or COLUMNS.search(s.text)
                       for v in s.elements or (Origin(s.text, s.indices + keys, outer_tuple=key if isinstance(key, ast.Tuple) else None),))
    if number(key, (int,)):
        i = ast.literal_eval(key)
        return result.union(*(s.fields[i] for s in sources if -len(s.fields) <= i < len(s.fields)))
    return result.union(*(field for s in sources for field in s.fields))


def irrefutable(pattern):
    if isinstance(pattern, ast.MatchAs):
        return pattern.pattern is None or irrefutable(pattern.pattern)
    return isinstance(pattern, ast.MatchOr) and any(map(irrefutable, pattern.patterns))


def fixed_index_rank(node, aliases):
    base, items = split_index(node)
    root = ast.unparse(base)
    names = (n.id for n in ast.walk(base) if isinstance(n, ast.Name) and n.id != root)
    lookup = " ".join([*(s for name in names for s in texts(aliases, name) if not re.search(r"\.shape(?:\[|$)", s)), root])
    ranks = []
    for source in aliases.get(root) or (Origin(""),):
        fields = project((source,), items[0]) if items and not (BODIES.search(root) or COLUMNS.search(root)) else None
        for origin in (source,) if fields is None else fields:
            ranks.append(index_rank(lookup, origin, items if fields is None else items[1:], aliases))
    return max(ranks, default=0)


def index_rank(lookup, source, items, aliases):
    text = f"{lookup} {source.text}"
    body, column = BODIES.search(text), COLUMNS.search(text)
    if not items or not (body or column) or lookup.endswith(".shape") or source.text.endswith(".shape"):
        return 0
    idx = source.indices
    reduced = len(idx) >= 3 or any(getattr(i, "value", None) is Ellipsis for i in idx[:-1])
    vector = text if COLUMNS.search(lookup) or not source.text else source.text
    limits = "limits" in vector and not (reduced and not isinstance(idx[-1], ast.Slice))
    known_vector = BODIES.search(source.text) or COLUMNS.search(source.text)
    selector = limits and ("limits" in source.text or not known_vector)
    selected = list(items[0 if idx else 1:-1]) if body or limits else []
    if limits and len(items) == 1 and source.is_limit_pair():
        selected.append(idx[1])
    pose = not column and ast.unparse(items[-1]) in (":3", "0:3", "3:", "3:7")
    if not pose and not (selector and (len(items) > 1 or source.is_limit_pair())):
        selected.append(items[-1])
    for index in selected if body else ():
        if configuration(ast.unparse(index), aliases):
            continue
        if isinstance(index, ast.Subscript) and root_body(index.slice, aliases):
            return len(items)
        if isinstance(index, ast.Call) and getattr(index.func, "attr", None) == "get" and index.args and root_body(index.args[0], aliases):
            return len(items)
        if isinstance(index, ast.Name) and any(s.endswith("['arm']") for s in texts(aliases, index.id)):
            return len(items)
    bounds = (b for i in selected for b in ((i.lower, i.upper) if isinstance(i, ast.Slice) else (i,)))
    return len(items) if any(number(bound, (int,)) for bound in bounds) else 0


def built_name(node):
    def parts_of(n):
        return [n, *parts_of(n.left), *parts_of(n.right)] if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add) else [n]
    parts = node.values if isinstance(node, ast.JoinedStr) else parts_of(node)
    return any(isinstance(part, ast.Constant) and isinstance(part.value, str)
               and (re.match(r"_arm(?![^\W_])", part.value)
                    or part.value.endswith(("joint", "link_")) and i + 1 < len(parts)
                    and not isinstance(parts[i + 1], ast.Constant)) for i, part in enumerate(parts))


def check_inputs(path, source):
    for node in ast.walk(tree := ast.parse(source, path)):
        match node:
            case (ast.Raise(exc=ast.Call(args=[message])) |
                  ast.Call(func=ast.Attribute(value=ast.Name(id="parser"), attr="error"), args=[message])):
                for part in message.values if isinstance(message, ast.JoinedStr) else (message,):
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        part.value = ""
    names, expected = {
        SETTINGS: ("TASKS|stem", "3f27157cc0e8c1e4"),
        WORKER: (r"args(?!\.(?!policy\b))|_factory|specification|module_name", "aee4543fa16f4d85"),
        WRAPPER: ("config|specification|module_name|offsets|state_history_offsets", "8f49d9e2075f7619"),
        NUMERICS: ("record|arrays|value", "74beaf7bb90a47ca"),
        MIMIC: (r"joint_pos_des|(?<!\.)joint_pos|gripper_action_dict", "58f2f740a7f539a4"),
        "simscale/utils/jparse_ik.py": ("gains|compute_ik_jparse", "183095b963417cff"),
        "simscale/utils/replay.py": ("joints|obs", "219b64ab197450fd"),
        "simscale/sysid/isaaclab.py": ("gains", "64f278e754e505f6"),
    }[path]
    pattern = re.compile(r"\b(?:" + names + r")\b")
    kinds = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.arg, ast.alias, ast.Call, ast.Compare, ast.FunctionDef)
    lines = [text for n in ast.walk(tree) if isinstance(n, kinds) and pattern.search(text := ast.unparse(n))]
    actual = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]
    if actual != expected:
        raise AssertionError(f"{path}: review the inputs matching {names} ({actual})")


def loader_symbols(path, tree):
    modules = {"importlib", "importlib.util", "importlib.machinery", "runpy", "builtins", "pkgutil", "__builtins__", "__main__"}
    known = LOADERS | modules | {"vars", "getattr", "copy", "deepcopy", "clone", "unbind"}
    names, assignments = {name: {name} for name in known}, []
    shadowed, imports, owners = set(), set(), {}
    module = path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
    packages = {a.asname or a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}

    def collect(node, scope=(tree,)):
        if isinstance(node, (*SCOPES, ast.Lambda)):
            shadowed.add((scope[-1], getattr(node, "name", None)))
            scope = (*scope, node)
        owners[node] = scope
        if isinstance(node, ast.arg) or isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            shadowed.add((scope[-1], node.arg if isinstance(node, ast.arg) else node.id))
        prefixes = ("", ".") if isinstance(scope[-1], ast.ClassDef) else ("",)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            level = getattr(node, "level", 0)
            base = ".".join([*path.split("/")[:-level], getattr(node, "module", "") or ""]).rstrip(".")
            for item in node.names:
                full = (base + "." + item.name).lstrip(".")
                if re.search(r"(^|\.)check_yam_", full):
                    raise AssertionError(f"{path}:{node.lineno} {ast.unparse(node)}")
                alias = item.asname or item.name
                if isinstance(node, ast.ImportFrom):
                    shadowed.add((scope[-1], alias))
                else:
                    imports.add((scope[-1], item.asname or item.name.split(".")[0]))
                source = "__main__" if full == module else full if full in modules else item.name
                if base == module or source in known:
                    assignments.extend((p + alias, ast.Name(source)) for p in prefixes)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            assignments.extend((p + t.id, node.value) for t in targets if isinstance(t, ast.Name) for p in prefixes)
        for child in ast.iter_child_nodes(node):
            eager = isinstance(node, (ast.arguments, ast.arg, *SCOPES)) and isinstance(child, (ast.expr, ast.keyword))
            collect(child, scope[:-1] if eager else scope)

    def symbol(node, aliases=None):
        callee = symbol(node.func, aliases) if isinstance(node, ast.Call) else set()
        if aliases and isinstance(node, ast.Name) and node.id in aliases:
            return names.get(node.id, set()).union(*(names.get(s, ()) for s in texts(aliases, node.id)))
        if aliases and isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            fields = project(aliases.get(node.value.id), node.slice)
            if fields is not None:
                return set().union(*(names.get(s.text, ()) for s in fields))
        match node:
            case ast.Call() if callee & {"import_module", "__import__"}:
                name = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
                if isinstance(name, ast.Constant) and name.value in modules:
                    return {name.value}
            case ast.Call(args=[obj, ast.Constant(value=str(key)), *_]) if "getattr" in callee:
                return symbol(ast.copy_location(ast.Attribute(obj, key, ast.Load()), node), aliases)
            case ast.Subscript(value=ast.Attribute(attr="modules"), slice=key) if getattr(key, "value", module) in (module, "__main__"):
                return {"__main__"}
            case ast.Call(args=[owner, *_]) | ast.Subscript(value=owner) | ast.Attribute(value=owner, attr="__dict__"):
                if (not isinstance(node, ast.Call) or callee & {"getattr", "vars"}) and symbol(owner, aliases) & modules:
                    raise AssertionError(f"{path}:{node.lineno} indirect loader {ast.unparse(node)}")
            case ast.Attribute(value=obj, attr=key):
                owner = symbol(obj, aliases)
                if "importlib" in owner and f"importlib.{key}" in modules:
                    return {f"importlib.{key}"}
                if "__main__" in owner or ast.unparse(obj).split(".")[-1] == module.split(".")[-1]:
                    return names.get(key, set())
                package = isinstance(obj, ast.Name) and obj.id in packages and not any((s, obj.id) in shadowed for s in owners[obj])
                return ({key} & known) if package else ({key} & known) | names.get("." + key, set())
        return names.get(getattr(node, "id", None), set())

    collect(tree)
    size = 0
    while (total := sum(map(len, names.values()))) > size:
        size = total
        for name, value in assignments:
            names.setdefault(name, set()).update(symbol(value))
    callees, local_names = {}, shadowed | imports
    for node, scope in owners.items():
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (scope[-1], node.func.id) not in local_names:
            callees.setdefault(scope[-1], set()).add(node.func.id)
    return symbol, owners, callees


def literal_text(node):
    match node:
        case ast.Constant(value=str(value)):
            return value
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            a, b = literal_text(left), literal_text(right)
            if a is not None and b is not None:
                return a + b
        case ast.Call(func=ast.Attribute(value=obj, attr="strip"), args=[], keywords=[]):
            if (text := literal_text(obj)) is not None:
                return text.strip()
    return None


def root_body(node, aliases):
    match node:
        case ast.Call(func=ast.Attribute(value=obj, attr="strip"), args=[], keywords=[]) if root_body(obj, aliases):
            return True
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        if (fields := project(aliases.get(node.value.id), node.slice)) is not None:
            return any(s.text == "'arm'" for s in fields)
        node = node.value
    if isinstance(node, ast.Name):
        return "'arm'" in texts(aliases, node.id)
    parts = ast.iter_child_nodes(node) if isinstance(node, (ast.JoinedStr, ast.FormattedValue)) else getattr(node, "elts", ())
    parts = (node.body, node.orelse) if isinstance(node, ast.IfExp) else parts
    return literal_text(node) == "arm" or any(root_body(p, aliases) for p in parts)


def scan(path, source, reviews=REVIEWS):
    expected = [(r.function, r.expression) for r in reviews if r.path == path]
    symbol, owners, callees = loader_symbols(path, tree := ast.parse(source, path))
    seen, sites, deferred, calls = Counter(), [], [], {}
    class_scopes, case_joins = {}, {}
    generators = {scope[-1] for n, scope in owners.items() if isinstance(n, (ast.Yield, ast.YieldFrom))}
    torch_names = {"torch", *(a.asname for a in owners if isinstance(a, ast.alias) and a.name == "torch" and a.asname)}

    def rows(sources):
        for source in sources:
            if source.row:
                yield Origin("", fields=source.row)
            elif source.elements or source.fields:
                yield from source.elements or frozenset().union(*source.fields)
            else:
                yield Origin(source.text, (*source.indices, ast.Name("_")))

    def resolve(value, inputs, *, preserve=False):
        if isinstance(value, ast.IfExp):
            return resolve(value.body, inputs, preserve=preserve) | resolve(value.orelse, inputs, preserve=preserve)
        name = ast.unparse(value) if preserve else ""
        indices = ()
        match value:
            case ast.Dict(keys=keys, values=values):
                sources = (ast.unparse(v) for k, v in zip(keys, values) if k is None or isinstance(v, (ast.Attribute, ast.Subscript)))
                origins = (s for key in sources for s in (texts(inputs, key) if key in inputs else (key,)))
                return frozenset({Origin(next((s for s in origins if BODY_LOOKUP.search(s)), "{}"), mapping=value)})
            case ast.Call(func=ast.Name(id="sorted"), args=[(ast.List() | ast.Tuple()) as seq], keywords=[]) if (
                    "sorted" not in inputs and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in seq.elts)):
                return resolve(ast.List(sorted(seq.elts, key=lambda e: e.value), ast.Load()), inputs)
            case ast.List() | ast.Tuple():
                fields = tuple(resolve(v, inputs) for v in value.elts)
                return frozenset({Origin("'arm'" if root_body(value, inputs) else "", fields=fields)})
            case ast.Call(func=ast.Name(id="zip" | "enumerate" as func), args=streams) if streams:
                data = streams if func == "zip" else streams[:1]
                row = tuple(frozenset(rows(resolve(stream, inputs, preserve=True))) for stream in data)
                if func == "enumerate":
                    row = (frozenset({Origin("")}), *row)
                return frozenset({Origin("", row=row)})
            case ast.Call() if (modules := symbol(value, inputs)):
                return frozenset(Origin(m) for m in modules)
            case ast.Call(func=ast.Name(id=fn)) if any(s.definition in generators for s in inputs.get(fn, ())):
                return frozenset(Origin(fn + "()", iterator=s.definition) for s in inputs[fn] if s.definition in generators)
            case (ast.Subscript(value=obj, slice=key) |
                  ast.Call(func=ast.Attribute(value=obj, attr="get"), args=[key, *_])) if root_body(key, inputs):
                owner = ast.unparse(obj)
                name = "" if configuration(owner, inputs) else f"{owner}['arm']"
            case ast.Subscript(value=ast.Name(id=key), slice=index) if (fields := project(inputs.get(key), index)) is not None:
                return fields
            case ast.Call() | ast.BinOp() | ast.Set() | ast.JoinedStr() | ast.Subscript() if root_body(value, inputs):
                name = "'arm'"
            case ast.Name(id=key) if key in inputs and not (BODIES.search(key) or COLUMNS.search(key)):
                return frozenset(s if s.text or s.fields or s.row or s.elements else Origin(key, s.indices) for s in inputs[key])
            case ast.Name() | ast.Attribute() | ast.Subscript() | ast.Constant(value="arm"):
                name = ast.unparse(value)
                _, indices = split_index(value)
            case ast.Call(func=ast.Name(id="reversed" | "iter" | "list" | "tuple"), args=[items]):
                return resolve(items, inputs, preserve=True)
            case ast.Call(func=fn) if "unbind" in symbol(fn, inputs):
                if isinstance(fn, ast.Attribute) and ast.unparse(fn.value) not in torch_names:
                    return resolve(fn.value, inputs, preserve=True)
                item = value.args[0] if value.args else next((kw.value for kw in value.keywords if kw.arg == "input"), None)
                if item is not None:
                    return resolve(item, inputs, preserve=True)
            case ast.Call(func=ast.Name() as fn, args=[item, *_]) if symbol(fn, inputs) & {"copy", "deepcopy", "clone"}:
                return resolve(item, inputs, preserve=True)
            case ast.Call(func=ast.Attribute(value=owner, attr="clone" | "detach" | "copy" | "deepcopy" | "contiguous" |
                                             "reshape" | "astype" | "view" | "tolist" | "cpu" | "numpy" | "float" | "to")):
                free_function = value.args and (value.func.attr == "deepcopy" or ast.unparse(owner) in ("torch", "copy", "np", "numpy"))
                return resolve(value.args[0] if free_function else owner, inputs, preserve=True)
            case ast.Call(func=ast.Attribute(attr="get"), args=[(ast.Constant() | ast.JoinedStr()) as key, *_]):
                name = f"[{ast.unparse(key)}]"
        outer = value.slice if isinstance(value, ast.Subscript) and isinstance(value.slice, ast.Tuple) else None
        root = re.match(r"^\w+", name)
        if root and root[0] in inputs and not (BODIES.search(name) or COLUMNS.search(name)):
            return frozenset(Origin((s.text or root[0]) + name[root.end():], s.indices + indices, outer_tuple=outer) for s in inputs[root[0]])
        return frozenset({Origin(name, indices, outer_tuple=outer)})

    def bind(target, sources, aliases):
        if isinstance(target, (ast.Tuple, ast.List)):
            parts = target.elts
            star = next((i for i, part in enumerate(parts) if isinstance(part, ast.Starred)), len(parts))
            for i, part in enumerate(parts):
                values = set()
                for s in sources:
                    if not s.fields:
                        vector = (BODIES.search(s.text) or COLUMNS.search(s.text)) and not re.search(r"\.shape(?:\[|$)", s.text)
                        if i == star and vector and not s.has_rows():
                            values.add(s)
                            continue
                        iterable = s.row or s.elements or vector
                        items = frozenset(rows((s,))) if iterable else frozenset()
                        values.update((Origin("", elements=items),) if i == star else items)
                    elif i == star:
                        values.add(Origin("", fields=s.fields[i:i + 1 + len(s.fields) - len(parts)]))
                    else:
                        index = i if i < star else i - len(parts)
                        if -len(s.fields) <= index < len(s.fields):
                            values.update(s.fields[index])
                bind(part.value if i == star else part, frozenset(values) or frozenset({Origin("")}), aliases)
        elif isinstance(target, ast.Name):
            aliases[target.id] = frozenset(s.bound_to(target.id) for s in sources)

    def join(target, other):
        for name, origins in other.items():
            target[name] = origins.union(target.get(name, ()))

    def record_call(scope, sources, aliases, *, consume=False):
        def functions(origins):
            return (s.definition for s in origins if s.definition and s.definition not in generators)

        pending = [s.iterator for s in sources if s.iterator] if consume else list(functions(sources))
        visited = set()
        while pending:
            definition = pending.pop()
            if definition in visited or owners[definition][-2] is not scope:
                continue
            visited.add(definition)
            closure = class_scopes[scope][0] if scope in class_scopes else aliases
            merged = case_joins.get(definition, {})
            join(calls[definition], {k: v for k, v in closure.items() if merged.get(k) != v})
            for name in callees.get(definition, ()):
                pending.extend(functions(aliases.get(name, ())))

    def block(children, aliases, function, parent, ignore_width=False, exceptional=None):
        pending = []
        for child in sorted(children, key=lambda n: not isinstance(n, ast.comprehension)):
            visit(child, aliases, function, parent, ignore_width, pending)
            if exceptional is not None:
                join(exceptional, aliases)
        for analyze in pending:
            analyze()

    def visit(node, aliases, function="", parent=None, ignore_width=False, pending=None):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            function = getattr(node, "name", function)
            args = node.args
            body = [node.body] if isinstance(node, ast.Lambda) else node.body
            for child in ast.iter_child_nodes(node):
                if not isinstance(child, ast.stmt) and child is not node.body:
                    visit(child, aliases, function, node, ignore_width)
            parameters = {arg.arg for arg in ast.iter_child_nodes(args) if isinstance(arg, ast.arg)}
            defaults, snapshots = {}, {}
            pairs = zip(reversed(args.posonlyargs + args.args), reversed(args.defaults))
            for arg, value in (*pairs, *zip(args.kwonlyargs, args.kw_defaults)):
                if value is not None:
                    bind(ast.Name(arg.arg), resolve(value, aliases), defaults)
            if not isinstance(node, ast.Lambda):
                calls[node] = snapshots
                aliases[function] = frozenset({Origin(function, definition=node)})
            closure, schedule = class_scopes.get(owners[node][-2], (aliases, pending))

            def visit_body():
                if isinstance(node, ast.Lambda) or node in generators and not snapshots:
                    join(snapshots, closure)
                local = {k: v for k, v in snapshots.items() if k not in parameters}
                block(body, local | defaults, function, node, ignore_width)

            if getattr(parent, "func", None) is node:
                visit_body()
            else:
                if not isinstance(node, ast.Lambda) and node not in generators:
                    schedule.append(lambda: join(snapshots, closure))
                deferred.append(visit_body)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            record_call(owners[node][-1], aliases.get(node.func.id, ()), aliases)
            if node.func.id in ("next", "anext", "tuple", "list", "sorted") and node.args:
                record_call(owners[node][-1], resolve(node.args[0], aliases), aliases, consume=True)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            record_call(owners[node][-1], resolve(node.func, aliases), aliases)
        if isinstance(node, ast.ClassDef):
            class_scopes[node] = class_scopes.get(owners[node][-2], (aliases, pending))
            block(ast.iter_child_nodes(node), class_scopes[node][0].copy(), node.name, node, ignore_width)
            aliases.pop(node.name, None)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                aliases.pop(item.asname or item.name.split(".")[0], None)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            aliases = aliases.copy()
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.comprehension)):
            visit(node.test if isinstance(node, ast.While) else node.iter, aliases, function, node, ignore_width)
            before = aliases.copy()
            if not isinstance(node, ast.While):
                visit(node.target, aliases, function, node, ignore_width)
                stream = resolve(node.iter, before, preserve=isinstance(node.target, ast.Name))
                record_call(owners[node][-1], stream, before, consume=True)
                bind(node.target, frozenset(rows(stream)), aliases)
            if isinstance(node, ast.comprehension):
                for condition in node.ifs:
                    visit(condition, aliases, function, node, ignore_width)
            else:
                block(node.body, aliases, function, node)
                join(aliases, before)
                block(node.orelse, aliases, function, node)
            return
        targets = ()
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            ignore_width |= parent is tree and len(targets) == 1 and (path, ast.unparse(targets[0])) in NOT_WIDTHS
        ignore_width |= isinstance(node, ast.keyword) and node.arg in ("num_envs", "figsize", "eef_subtask_constraint_tuple")
        ignore_width |= isinstance(parent, ast.Slice) and parent.upper is node and ast.unparse(parent) == "3:7"
        loaders = symbol(node, aliases) & LOADERS
        if loaders and not isinstance(getattr(node, "ctx", None), ast.Store):
            if isinstance(parent, ast.Call) and parent.func is node:
                args = [*parent.args, *(kw.value for kw in parent.keywords)]
                literals = all(isinstance(n, (ast.Constant, ast.Tuple, ast.List, ast.Load, ast.Dict))
                               for arg in args for n in ast.walk(arg))
                if (not literals or loaders & {"_factory", "create_policy", "exec_module"} or args and loaders & {"exec", "eval"}
                        or re.search(r"['./\\\\]check_yam_", ast.unparse(parent))):
                    seen[function, ast.unparse(parent)] += 1
            elif not (isinstance(parent, ast.Assign) and all(isinstance(t, ast.Name) for t in parent.targets)):
                raise AssertionError(f"{path}:{node.lineno} indirect loader {ast.unparse(node)}")
        if isinstance(node, (ast.Call, ast.Subscript, ast.keyword, ast.Compare)):
            target = node.func if isinstance(node, ast.Call) else node.value if isinstance(node, ast.Subscript) else node
            names = [n.id for n in ast.walk(target) if isinstance(n, ast.Name) and (n.id.endswith("_names") or not root_body(n, aliases))]
            keys = {name for name in names if any(re.search(r"""\[['"]|\{\}""", s) for s in texts(aliases, name))}
            lookup = " ".join([*(k for k in names if k.endswith("_names") or k not in keys),
                               *(s for k in names for s in texts(aliases, k)),
                               *(n.attr for n in ast.walk(target) if isinstance(n, ast.Attribute)),
                               target.arg if isinstance(target, ast.keyword) and target.arg else ""])
            args = [a.value if isinstance(a, ast.keyword) else a for a in ast.iter_child_nodes(node)]
            lookup = re.sub(r"""\[['"].*?['"]\]""", "", lookup)
            if BODY_LOOKUP.search(lookup) and any(root_body(arg, aliases) for arg in args):
                sites.append(node.lineno)
        if (isinstance(node, ast.Constant) and isinstance(node.value, str) and NAMES.search(node.value)
                or isinstance(node, ast.Constant) and not ignore_width and type(node.value) is int and node.value in WIDTHS
                or isinstance(node, ast.Attribute) and node.attr in ("left_arm", "right_arm")
                or isinstance(node, (ast.JoinedStr, ast.BinOp)) and path != "simscale/robot/manipulator.py" and built_name(node)
                or isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) in WIDTHS
                and all(number(item, (int, float, complex)) for item in node.elts)):
            sites.append(node.lineno)
        chained = isinstance(parent, ast.Subscript) and parent.value is node and not string_key(parent.slice)
        if isinstance(node, ast.Subscript) and not chained and (rank := fixed_index_rank(node, aliases)):
            key = function, ast.unparse(node)
            if key in expected or path in PENDING and rank == 1:
                seen[key] += 1
            else:
                sites.append(node.lineno)
        if isinstance(node, ast.Match):
            visit(node.subject, aliases, function, node)
            before, outcomes = aliases.copy(), {}
            for case in node.cases:
                branch = before.copy()
                visit(case.pattern, branch, function, case)
                if irrefutable(case.pattern):
                    before.clear()
                if case.guard:
                    visit(case.guard, branch, function, case)
                    join(before, branch)
                deferred.append(lambda scope=branch: scope.update((k, v) for k, v in aliases.items() if outcomes.get(k) != v))
                block(case.body, branch, function, case)
                for statement in case.body:
                    if statement in calls:
                        case_joins[statement] = outcomes
                join(outcomes, branch)
            join(outcomes, before)
            aliases.update(outcomes)
            return
        if isinstance(node, ast.If):
            visit(node.test, aliases, function, node)
            alternate = aliases.copy()
            block(node.body, aliases, function, node)
            block(node.orelse, alternate, function, node)
            join(aliases, alternate)
            return
        if isinstance(node, (ast.Try, ast.TryStar)):
            exceptional = aliases.copy()
            block(node.body, aliases, function, node, exceptional=exceptional)
            block(node.orelse, aliases, function, node)
            for handler in node.handlers:
                branch = exceptional.copy()
                visit(handler, branch, function, node)
                join(aliases, branch)
            if node.finalbody:
                join(exceptional, aliases)
                assigned = {n.id for stmt in node.finalbody for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                block(node.finalbody, exceptional, function, node)
                aliases.update((k, v) for k, v in exceptional.items() if k in assigned)
            return
        block(ast.iter_child_nodes(node), aliases, function, node, ignore_width)
        if isinstance(node, ast.withitem) and node.optional_vars:
            bind(node.optional_vars, resolve(node.context_expr, aliases), aliases)
        if targets:
            sources = resolve(node.value, aliases)
            for target in targets:
                bind(target, sources, aliases)

    visit(tree, {})
    for visit_body in deferred:
        visit_body()
    if len(expected) != len(set(expected)) or seen != Counter(expected):
        raise AssertionError(f"{path}: missing {Counter(expected) - seen}, unreviewed {seen - Counter(expected)}")
    if expected and reviews is REVIEWS:
        check_inputs(path, source)
    return sites


class RobotNamesTest(unittest.TestCase):
    def test_scope(self):
        configs = {"simscale/configs/robot/yam.yaml"}
        for path in ("scripts/run_yam_hardware.py", "scripts/checks/check_yam_a.py", "simscale/robot/yam/arm/model.py", "packages/check.py"):
            self.assertFalse(shared(path, configs), path)
        for name in ("check_common", "run_yam_baseline", "check_robot_timing", "sub/check_yam_a"):
            self.assertTrue(shared(f"scripts/checks/{name}.py", configs), name)
        self.assertTrue(shared("simscale/robot/new/model.py", configs))
        self.assertFalse(scan("simscale/robot/manipulator.py", 'f"{side}_arm"'))
        self.assertFalse(scan(NUMERICS, "DAMPING_RETRIES = 6", ()))
        self.assertTrue(scan(NUMERICS, "def f(): DAMPING_RETRIES = 6", ()))

    def test_fixed_lookups(self):
        for source in (
            "keys = sorted(['tool', 'arm'])\nrobot.body_names.index(keys[0])",
            "head, *rest = actions[:][:]\nrest[0]", "head, *rest = actions[:n, :]\nrest[0][2]",
            "v = actions\nfor i in [0]:\n def f(): return v[:, 2]\n v = None\nv = actions\nf()",
            "v = labels\nif c:\n def f(): return v[:, 2]\nv = actions\nf()",
            "for row in torch.unbind(input=actions): row[2]", "import torch as th\nfor row in th.unbind(actions): row[2]",
            "if c:\n x = actions\n class C: y = x[2]\n x = labels",
            "for i, row in enumerate(actions.squeeze(0)): row[2]",
            "v = actions\ndef f(): return nullcontext(v[:, 2])\nwith f() as v: pass\nv = labels",
            "for body_pose_w in samples: body_pose_w[2, :3]", "for row in np.asarray(actions): row[2]", "for row in actions.squeeze(): row[2]",
            "body = {'arm': 1} if flag else (1, 2)\nif flag:\n idx = body['arm']\n body_pos_w[:,idx,:]",
            "for joint_pos_limits in (actions, robot.data.joint_pos_limits[i]): joint_pos_limits[:, 1]",
            "for joint_pos_limits in (robot.data.joint_pos_limits[i], actions): joint_pos_limits[:, 1]",
            *(f"for row in {stream}: row[2]" for stream in (
                "list(actions)", "tuple(actions)", "sorted(actions)", "actions.unbind(0)", "torch.unbind(actions)",
            )),
            "pairs = zip(ids, list(actions))\nfor i, row in pairs: row[2]",
            'r = "arm"\nrobot.body_names.index(r)', 'obs[f"{side}_joint_pos"][:, 2]', 'robot.body_names.index(f"arm")',
            "q[3]", "kp[5]", "size = 6", "q = other\nq[-1]", "values[6:7]", "actions[limits][2]",
            'body_indices = {"arm": 0}\nbody_indices["arm"]', "x = torch.clone(q)\nx[3]", 'frames = {"arm": robot.bodies[0]}\nframes["arm"]',
            "x = copy.copy(actions)\nx[3]", "actions[7]", "q[3]['k']",
            *(f"x = arm.data.joint_pos.torch.{op}()\nx[:, 2]" for op in ("clone", "detach", "copy")),
            "r.right_arm", '"joint" + ("" + str(i))', 'body_ids = {**robot.body_ids}\nbody_ids["arm"]', 'link_names.index("arm")',
            "actions = data\nrow = actions[i]\nrow[2]",
            'ids = {**robot.body_ids}\nids["arm"]', 'robot.body_ids["arm"]', 'body_ids = {"arm": 1}\nbody_ids["arm"]',
            'root = "arm"\nroot in robot.body_names', 'side + "_arm"', 'ids = robot.body_ids\nd = {**ids}\nd["arm"]',
            'bodies = {"arm": robot.bodies[0]}\nbodies["arm"]', 'f"link_{i}"',
            'bodies = {}\nfor b in robot.bodies: bodies[b.name] = b\nbodies["arm"]',
            'f"LeftArm/{key}"', "actions[0][1]", 'bodies = cfg["bodies"]\nbodies = {"arm": 0}\nbodies["arm"]',
            'body_by_name = {b.name: b}\nbody_by_name["arm"]', 'body_ids = {"arm": 1}\nids = body_ids\nids["arm"]',
            '("a" + ("b" + "joint")) + str(i)', 'prefix + "joint" + str(i)', '"abc_joint1"',
            """robot.body_names.index(f"{'arm'}")""", 's=robot.body_names\ns.index("arm")',
            "x = actions\nx: list\nx[2]",
            "row = arm.data.body_pose_w.torch[env_id]\nrow[2, :3]", 'x = obs.get(f"{side}_joint_pos")\nx[3]',
            'for i, row in enumerate(episode.data["actions"]): fixed = row[2]',
            "x = actions\n(lambda: x[2])()\nx = []",
            'body_names = cfg.get("body_names", [])\nbody_names.index("arm")', 'robot.body_names.index("arm")',
            'robot.body_names.index("arm" if use_root else other)', 'robot.find_bodies(["arm"])',
            "np.r_[1, 2, -3, 4, 5, 0]",
            "row = arm.data.joint_pos_limits.torch[env_id]\nrow[2, 0]", '"arm" in robot.body_names',
            "(x := actions)\nx[3]", "actions = get_actions()\nx = actions\nx[:, 2]", 'robot.find_bodies(name_keys=["arm"])',
            "x, y = actions, other\nx[:, 2]", 'SceneEntityCfg("x", body_names=["arm"])',
            "x = r.joint_pos\ny = x\ny[-1]", "a = body_pose_w\na[:, 2, :3]",
            "v = actions\ndef f(): return v[3]", "[x[1] for x in actions]", "x = actions\n[x for x in rows]\nx[1]", "for x in actions: x[0]",
            "v = actions\nrow = v[i]\nrow[2]", "x = actions\nlambda x: x\nx[2]", "for x in (q, kp): x[3]",
            "actions[:, :-1]", "with actions as x: x[3]",
            "class C:\n def f(self): return x[3]\nx = actions", "q = other\nv = q\nv[3]", "x = actions if flag else q\nx[1]",
            "joint_pos_limits[:, 1, :]", "joint_vel[:, :3]", "actions[0, 2]['x']", "x = actions\nif replace: x = other\nelse: y = x[1]",
            "x = actions\nif replace: x = other\ny = x[1]", "x = actions\nx, y = other, x\ny[:, 2]", "x = actions if flag else actions.shape\nx[2]",
            "keys = ['arm']\nfor k in keys: robot.find_bodies(k)",
            "keys = ['arm']\nrobot.find_bodies(keys[0])", "for pair in enumerate(actions): pair[1][2]",
            "data = joint_pos_limits\nfor actions in batches: data = actions\ndata[:, 1]",
            "data = joint_pos_limits if limited else actions\ndata[:, 1]",
            "keys = ['arm']\nrobot.find_bodies(keys)",
            "data = joint_pos_limits\ntry: data = actions\nfinally: cleanup()\ndata[:, 1]",
            *(f"body = {{'arm': 1}}\nidx = {lookup}\nrobot.data.body_pos_w[:, idx, :]" for lookup in ("body['arm']", "body.get('arm')")),
            "body = {'arm': 1}\nrobot.data.body_pos_w[:, body.get('arm'), :]",
            "data = actions\ntry: data = labels\nfinally: data = actions if flag else labels\ndata[:, 2]",
            "body_names = ['arm', 'tool']\nbody_names.index('arm')",
            "for i, row in zip(ids, joint_pos_limits): row[2, 0]",
            "body = {'arm': 1}\nkey = 'arm'\nidx = body[key]\nbody_pos_w[:, idx, :]",
            "[row[2] for i, row in zip(range(len(actions)), actions)]",
            "values=actions\nwhile run: values=other\nvalues[:, 2]",
            *(f"def selected({param}): return values[:, 2]" for param in ("values=actions", "*, values=actions", "values=actions, /")),
            *(f"from {mod} import {fn}\nvalues = {fn}(actions)\nvalues[:, 2]" for mod, fn in (("copy", "copy"), ("torch", "clone"))),
            *(f"values = actions\nfor other in others: values = other\n{end}values[:, 2]" for end in ("", "else: ")),
            *(f"values = actions\ntry: values = others['alternate']\n{end}: values[:, 2]"
              for end in ("except KeyError", "except* KeyError", "finally")),
            "values=actions\ntry: load()\nexcept ValueError: values=other\nelse: values[:, 2]",
            *(f"body = {{'arm': 1}}\nrobot.data.body_pos_w[:, body['arm']{tail}]" for tail in ("", ", :")),
            "pair = (actions, aux)\nvalues, other = pair\nvalues[:, 2]", "pair = (aux, actions)\nsaved = pair\nother, values = saved\nvalues[:, 2]",
            "pairs = zip(ids, actions)\n[row[2] for i, row in pairs]",
            "values = actions\npairs = zip(ids, values)\nvalues = labels\nfor i, row in pairs: row[2]",
            *(f"values = actions.{op}\nvalues[:, 2]" for op in (
                "reshape(batch, width)", "astype(float)", "numpy().copy()", "to('cpu').clone()", "view(-1, width)", "float()", "to('cpu')")),
            "bodies = load()\nids = bodies\nids['arm']", "bodies, other = {'arm': 1}, None\nbodies['arm']",
            "pair = (None, {'arm': 1})\nother, body_ids = pair\nbody_ids['arm']",
            "v = actions\nvalues = v.numpy().copy()\nvalues[:, 2]", "for row in iter(actions): row[2]", "for row in actions.tolist(): row[2]",
            "joint_pos_limits = joint_pos_bounds\njoint_pos_limits[:, 2, :]",
            "for row in reversed(actions): row[2]", "v = actions\nfor row in reversed(v): row[2]",
            "v = actions.cpu().numpy()\nv[:, 2]", "for i, row in enumerate(actions.float()): row[2]",
            "values = robot.data.joint_pos.torch.cpu()\nvalues[:, 2]",
            "row = joint_pos_limits[i]\nrow[2]",
            *(f"lower = joint_pos_limits[{axes}, 0]\nlower[:, 2]" for axes in ("...", ":, :")),
            "bounds = joint_pos_limits[i, 2]\nbounds[0]", "bounds = joint_pos_limits[i][-2]\nbounds[1]",
            "pair = (actions, labels)\nvalues = pair[0]\nvalues[:, 2]", "pair = (actions, labels)\npair[-2][:, 2]",
            "bounds = joint_pos_limits[i, j] if limited else actions[i]\nbounds[0]",
            "robot.body_names.index('arm'.strip())", "robot.body_names.index('arm' + '')", "name = ' arm '.strip()\nrobot.body_names.index(name)",
            "match x:\n case 1: pair = None\n case _: pair = (actions, labels)\nif pair is not None: pair[0][:, 2]",
            "match x:\n case 1: v = joint_pos_limits[i]\n case _: v = body_pose_w\nv[:, 1]",
            "match x:\n case 1: v = (labels,)\n case _: v = body_pose_w\nrow = v[i]\nrow[2, :3]",
            "def f(samples):\n for body_pose_w in samples: body_pose_w[2, :3]\nf(robot.data.body_pose_w)",
            "match x:\n case 1: v = (labels,)\n case _: v = joint_pos_limits\nlower = v[..., 0]\nlower[:, 2]",
            "v = labels\ndef f(): yield v[:, 2]\nit = f()\nv = actions\nnext(it)",
            "limits = actions\nlimits[:, 1]",
            "v = actions\ndef f(): return nullcontext(v[:, 2])\nwith f() as v: pass\nv = actions",
            "values = actions\ndef f(saved=values): return saved[:, 2]\nvalues = labels\nf()",
            "values = actions\nf = lambda saved=values: saved[:, 2]\nvalues = labels\nf()",
            "v = actions\nif enabled:\n def f(): return v[:, 2]\n result = f()\nv = labels",
            *(f"{start}:\n def f(): return v[:, 2]\n v = actions\n f(){end}"
              for start, end in (("with ctx", ""), ("if c", ""), ("for x in xs", ""), ("while c", ""), ("try", "\nfinally: pass"))),
            "match x:\n case _ if (v := actions) is None: pass\n case _: v[:, 2]", "match x:\n case _: f = lambda: v[:, 2]\nv = actions\nf()",
            "item, other = actions\nitem[2]", "*rest, item = obs, labels, actions\nitem[:, 2]",
            "head, *rest = actions\nrest[i][2]", "head, *rest = actions\nrest[0]",
            "v = actions\ndef f(): yield v[:, 2]\nit = f()\nnext(it)\nv = labels",
            "it = torch.unbind(actions)\nfor row in it: row[2]",
            "head, *rest = actions[:, :]\nrest[0][2]", "head, *rest = obs, actions, labels\nrest[0][:, 2]",
            "data = actions\nmatch choice:\n case 1: data = labels\n case _: pass\ndata[:, 2]",
            "name = 'arm'\nrobot.body_names.index(name.strip())",
            "def outer():\n class C:\n  def f(self): return x[3]\n x = actions",
            "import copy\nv = copy.deepcopy(actions)\nv[:, 2]", "v = actions.contiguous()\nv[:, 2]",
        ):
            with self.subTest(source=source):
                self.assertTrue(scan("scripts/test.py", source))

    def test_allowed_lookups(self):
        for source in (
            "head, *rest = actions[:n, :]\nrest[0]", "rows = actions[::step, :]\nhead, *rest = rows\nrest[0]",
            *(f"v = actions\ndef f(): return v[:, 2]\n{stmt}\nf()\nv = None"
              for stmt in ("from builtins import print as f", "class f: pass")),
            "keys = sorted(['tool', 'arm'])\nrobot.body_names.index(keys[1])",
            "v = actions\ndef f(): return v[2]\nf = print\nf()\nv = labels",
            "import numpy as np\nclass Mod:\n from importlib import import_module as load\n"
            "def read(path):\n import numpy as np\n return np.load(path)",
            "v = actions\ndef check(): return v[:, 2]\ndef run(check): check()\nrun(report)\nv = labels",
            "def even(n): return n == 0 or odd(n - 1)\ndef odd(n): return n != 0 and even(n - 1)\neven(2)",
            "for pair in zip(actions, obs): pair[1]", "for pair in enumerate(actions): pair[0]",
            "data = actions\ntry: data = labels\nfinally: cleanup()\ndata[2]",
            "f(num_envs=sum(n for n in range(6)))",
            "joint_pos_limits = bounds\njoint_pos_limits[:, joint, 0]", "dims = actions[rows, :].shape\ndims[0]",
            "ids=cfg\nbody_pos_w[:,ids['arm']]", "cfg={'arm':1}\nids=cfg\nidx=ids['arm']\nbody_pos_w[:,idx]",
            "limits = None\nif c: limits = robot.data.joint_pos_limits\nlimits[:, j, 1]",
            'body = {"arm": 1}\nbody["arm"]', "dims = None\nif c: dims = actions.shape\ndims[0]",
            "robot.data.body_pos_w[:, cfg[\"arm\"]]",
            "model.eval()",
            "robot.data.body_pos_w[:, cfg.get(\"arm\")]", '"arm"', 'body_cfg = {"arm": robot.body_names}\nbody_cfg["arm"]',
            "cfg={\"arm\":1}\nidx=cfg[\"arm\"]\nrobot.data.body_pos_w[:,idx,:]", "d = {k: q}\nd[0]", "v[3:7]",
            '"xjoint1"',
            'from importlib import import_module as load\nload("math")\nnp.load(path)',
            'body_key = "arm"\nbody_key in cfg',
            "counts = {key: actions.shape[0]}\ncounts[0]", 'cfg["body"]["arm"]', "joint_pos_limits[:, joint, 0]", "q[()]",
            'body_sensor_ids = cfg["sensor_ids"]\nbody_sensor_ids["arm"]', 'b = cfg["body"]\nb["arm"]', 'nobody("arm")',
            *(f"import numpy as np\nclass Mod:\n from importlib import import_module as load\n{extra}np.load(path)"
              for extra in ("", "def unrelated(np): return np\n", "def unrelated(): np = None\n")),
            'body_cfg = {"arm": 1}\nbody_cfg["arm"]', 'cfg.get("body", {}).get("arm")', '{"arm": "key"}',
            "q.shape[0]",
            "class C:\n def f(self):\n  from runpy import run_path as load\nobj.load(path)",
            "fn(num_envs=(n := 6))",
            'cfg = {"body": {"arm": 1}}\nbody = cfg.get("body", {})\nbody["arm"]',
            "f(num_envs=6, figsize=(12, 7))",
            'cfg = {"body": {"arm": 1}}\nbody = cfg["body"]\nbody["arm"]',
            'importlib.import_module("my_check_yam_tools")',
            'robot.find_bodies(cfg["arm"])',
            "body_pose_w[:, i, 3:7]", "actions[0, i]", "body_pos.shape[0][1]", "[x for x in actions]\nx[1]", "x = actions\nx = list()\nx[2]",
            "load = il.import_module\nload('math')", "x = actions\ndef f(x): return x[2]", "def f(): x = actions\ndef g(): x[2]",
            "pair = (actions, labels)\nvalues, other = pair\nother[:, 2]", "pairs = zip(ids, actions)\nfor i, row in pairs: i[2]",
            "pair = (actions, labels)\npair[-1][:, 2]", "keys = ['arm', 'tool']\nrobot.body_names.index(keys[1])",
            "cfg = load()\nc = cfg\nidx = c['arm']\nbody_pos_w[:, idx]",
            "lower = joint_pos_limits[..., 0]\nlower[i]",
            *(f"bounds = joint_pos_limits[{axes}, :]\nbounds[:, j, 1]" for axes in ("...", ":, :")),
            "body, other = {'arm': 1}, None\nbody['arm']", "pair = (None, {'arm': 1})\nother, cfg = pair\ncfg['arm']",
            "values = summary(actions)\nvalues[:, 2]", "for row in reversed(labels): row[2]", "values = labels.to('cpu').clone()\nvalues[:, 2]",
            "values = labels.astype(float)\nvalues[:, 2]", "bounds = joint_pos_limits[i, j]\nbounds[0]",
            "bounds = joint_pos_limits[i, j]\nsaved = bounds\nsaved[-1]", "robot.body_names.index('arm' + 's')",
            "robot.body_names.index('farm'.strip())",
            "match x:\n case 1:\n  v = labels\n  def f(): return v[:, 2]\n case _:\n  v = actions\n  def f(): pass\nf()",
            "values = labels\ndef f(saved=values): return saved[:, 2]\nvalues = actions\nf()",
            "values = actions\ndef f(): return values[:, 2]\nvalues = labels\nf()",
            "v = labels\nif enabled:\n def f(): return v[:, 2]\n result = f()\nv = actions",
            *(f"{prefix}body_pos_w, _ = {v}\nbody_pos_w[0, :, :3]" for prefix, v in (("", "get_poses()"), ("result = get_poses()\n", "result"))),
            *(f"{prefix}joint_pos_limits, _ = {v}\njoint_pos_limits[0, :, 1]"
              for prefix, v in (("", "get_limits()"), ("result = get_limits()\n", "result"))),
            *(f"n, _ = actions.shape{key}\ntorch.arange(n)[1:]" for key in ("", "[:2]")),
            "for body_pose_w, _ in get_batches(robot.data.body_pose_w): body_pose_w[0, :, :3]",
            "match x:\n case 1: v = (labels,)\n case _: v = joint_pos_limits\nbounds = v[i, j]\nbounds[0]",
            "for body_pose_w, _ in get_batches(): body_pose_w[0, :, :3]", "for joint_pos_limits, _ in get_batches(): joint_pos_limits[0, :, 1]",
            *(f"match x:\n case 1: pair = {empty}\n case _: pair = (robot.data.body_pose_w,)\n"
              "if pair:\n body_pose_w = pair[0]\n body_pose_w[0, :, :3]" for empty in ("()", "None")),
            "bounds = joint_pos_limits[i, j] if enabled else None\nif bounds is not None: bounds[0]",
            *("match x:\n case 1: v = actions\n case _:\n  v = labels\n  f = lambda: v[:, 2]\n  f()" + tail
              for tail in ("", "\nfor y in ys: pass", "\nif c: pass", "\ntry: pass\nfinally: pass", "\nmatch c:\n case _: pass")),
            *(f"v = actions\nmatch x:\n case {p} if (v := labels) is None: pass\n case _: v[:, 2]" for p in ("_", "_ as y")),
            "item, other = labels\nitem[2]", "*rest, item = obs, actions, labels\nitem[:, 2]", "head, *rest = actions[:, :]\nrest[0]",
            "v = actions\ndef f(): yield v[:, 2]\nit = f()\nv = labels\nnext(it)",
            "head, *rest = actions, labels, obs\nrest[0][:, 2]",
            "data = actions\nmatch choice:\n case 1: data = labels\n case _: data = obs\ndata[:, 2]",
            "name = 'farm'\nrobot.body_names.index(name.strip())",
            "import copy\nv = copy.deepcopy(labels)\nv[:, 2]", "v = labels.contiguous()\nv[:, 2]",
        ):
            with self.subTest(source=source):
                self.assertFalse(scan("scripts/test.py", source))

    def test_saved_loaders(self):
        path = "simscale/robot/robot.py"
        call = "getattr({}, 'run_' + 'path')('scripts/checks/check_yam_demos.py')"
        for source in (
            *(f"if c:\n runner, _ = runpy, None\n def f(): {call.format('runner')}\n {use}\n runner, _ = logging, None"
              for use in ("def g(x=f()): pass", "pair = (f, None)\n pair[0]()")),
            f"runner, _ = logging, None\nif c:\n def f(): {call.format('runner')}\nrunner, _ = runpy, None\nf()",
            f"runner, _ = runpy, None\ndef f(n): return g(n - 1) if n else {call.format('runner')}\n"
            "def g(n): return f(n)\ng(1)\nrunner, _ = logging, None",
            f"if c:\n runner, _ = logging, None\n def f(): {call.format('runner')}\n f()\n runner, _ = runpy, None\n def g(): f()\n g()",
            f"runner, _ = runpy, None\ndef f(): {call.format('runner')}\ndef g(): f()\ndef h(): g()\nh()\nrunner, _ = logging, None",
            f"runner, _ = runpy, None\ndef g(): f()\ndef f(): {call.format('runner')}\ng()\nrunner, _ = logging, None",
            f"if c:\n runner, _ = runpy, None\n def f(): {call.format('runner')}\n def g(): f()\n g()\n runner, _ = logging, None",
            f"runner, _ = logging, None\ndef f(): {call.format('runner')}\nf()\nrunner, _ = runpy, None\ndef g(): f()\ng()",
            f"runner, _ = runpy, None\nwith ctx:\n def f(): {call.format('runner')}\n f()\nrunner, _ = logging, None",
            f"match x:\n case _:\n  def f(): {call.format('runner')}\n  runner, _ = runpy, None\n  f()",
            f"runner = runpy\ndef f(saved=runner): {call.format('saved')}\nrunner = logging\nf()",
            f"match x:\n case 1: pair = ()\n case _: pair = (runpy,)\nif pair:\n runner = pair[0]\n {call.format('runner')}",
            f"pair = None, runpy\n{call.format('pair[1]')}",
            *(f"{start}:\n def f(): {call.format('runner')}\n runner, other = runpy, None\n f(){end}"
              for start, end in (("with ctx", ""), ("if c", ""), ("for x in xs", ""), ("while c", ""), ("try", "\nfinally: pass"))),
            f"runner, other = runpy, None\nif enabled:\n def f(): {call.format('runner')}\n"
            " if skip: pass\n else: f()\n runner, other = logging, None",
            *(f"runner, other = runpy, None\nif enabled:\n def f(): {call.format('runner')}\n f()\n{pad}runner, other = logging, None"
              for pad in ("", " ")),
        ):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, "indirect loader"):
                scan(path, "import runpy, logging\n" + source)
        safe = f"runner, _ = logging, None\ndef f(): {call.format('runner')}\ndef g(): f()\ng()"
        self.assertFalse(scan(path, "import runpy, logging\n" + safe))
        self.assertFalse(scan(path, f"import runpy, logging\npair = logging, runpy\n{call.format('pair[0]')}"))

    def test_limit_slice_locations(self):
        for batch in ("i", ":"):
            self.assertEqual(scan("scripts/test.py", f"bounds = joint_pos_limits[{batch}, :2, :]\nbounds[:, 0]"), [1])
        self.assertEqual(scan("scripts/test.py", "bounds = joint_pos_limits[:, :6]\nbounds[..., 1]"), [1])

    def test_module_bindings(self):
        call = "getattr(runner, 'run_' + 'path')('scripts/checks/check_yam_demos.py')"
        for source in (
            f"runner, other = runpy, None\n{call}",
            f"pair = (None, runpy)\nother, runner = pair\n{call}",
            f"pair = (runpy, None)\nrunner = pair[0]\n{call}",
            f"import importlib\ndef run(runner=importlib.import_module('runpy')): {call}\nrun()",
            f"def run(runner=runpy): {call}\nrun()",
            f"def run(*, runner=runpy): {call}\nrun()",
        ):
            line = source.partition(call)[0].count("\n") + 2
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, rf"simscale/robot/robot\.py:{line} indirect loader"):
                scan("simscale/robot/robot.py", "import runpy\n" + source)
        self.assertFalse(scan("scripts/test.py", f"def run(runner=logger): {call}\nrun()"))
        with self.assertRaisesRegex(AssertionError, "scripts/test.py:2 indirect loader"):
            scan("scripts/test.py", "import runpy\nload = getattr(runpy, '__dict__')['run_path']\nload(path)")

    def test_indirect_module_loads(self):
        for source in (
            *(f"import importlib\nrunner{annotation} = importlib.import_module('runpy')\n"
              "getattr(runner, 'run_' + 'path')('scripts/checks/check_yam_demos.py')" for annotation in ("", ": object")),
            "import importlib.machinery as m\ngetattr(m, 'Source' + 'FileLoader')('mod', 'scripts/checks/check_yam_demos.py')",
            "import importlib.util as util\ngetattr(util, 'spec_' + 'from_file_location')('mod', 'scripts/checks/check_yam_demos.py')",
            "from importlib import import_module\nrunner = import_module(name='runpy')\ngetattr(runner, 'run_' + 'path')(path)",
        ):
            with self.subTest(source=source), self.assertRaises(AssertionError):
                scan("simscale/robot/spec.py", source)

    def test_loads_even_in_pending(self):
        with self.assertRaises(AssertionError):
            scan("simscale/evaluation/__init__.py", 'from runpy import run_path as run\nfrom .. import evaluation as m\nm.run("check_yam_a.py")')
        for source in ('import runpy\nfrom builtins import getattr as get\nget(runpy, "run_path")("check_yam_a.py")',
                       "f(il.import_module)", "from . import check_yam_a", "__builtins__['__import__'](t)", "loader.exec_module(m)",
                       'from runpy import run_path as run\nfrom .. import evaluation as ev\nev.yam_policy_wrapper.run("check_yam_a.py")',
                       "import importlib as load\nload = load.import_module\nload('scripts.checks.check_yam_demos')",
                       *(f"class Mod:\n from importlib import import_module as load\n{call}('check_yam_demos')"
                         for call in ("Mod.load", " load", " f = load\nMod.f", "Mod().load", "A = Mod\nA.load", "m = Mod()\nm.load",
                                      "def f(): import math as m\nm = Mod\nm.load", "import math as m\ndef f(m): m.load",
                                      "import x\ndef f(x):\n def g(): x.load",
                                      " def f(self): self.load", " @classmethod\n def f(cls): cls.load", "class B(Mod): pass\nB.load")),
                       'from runpy import run_path as run\nfrom .yam_policy_wrapper import run as r\nr("check_yam_a.py")',
                       "class C:\n if x: from runpy import run_path as load\nC.load(path)", "from ..checks import check_yam_a",
                       *(f'from runpy import run_path as run\n{owner}.run("check_yam_a.py")'
                         for owner in ('import sys\nsys.modules["simscale.evaluation.yam_policy_wrapper"]', "import sys\nsys.modules[__name__]",
                                       "import simscale.evaluation.yam_policy_wrapper as m\nm", "from . import yam_policy_wrapper as m\nm",
                                       "from simscale.evaluation import yam_policy_wrapper as m\nm", "import __main__ as mod\nmod")),
                       "class C:\n class D:\n  from runpy import run_path as load\nC.D.load(path)", "exec('import check_yam_a')",
                       "import scripts.checks.check_yam_a as c", "create_policy(config={})", "import_module('check_' + 'yam_a')",
                       "import importlib\nload = vars(importlib)['import_module']\nload('check_yam_demos')",
                       "from simscale.evaluation.worker import _factory\n_factory('scripts.checks.check_yam_demos:export_files')",
                       "importlib.__dict__['import_module']('scripts.checks.check_yam_a')", "spec_from_file_location('ok', path)",
                       "getattr(importlib, 'import_' + 'module')(target)", "eval(\"__import__('check_yam_a')\")",
                       "if X:\n def f(): load(target)\nfrom importlib import import_module as load",
                       "from importlib import import_module as f\nif dry: from builtins import print as f\nf(target)",
                       "f = lambda: load('check_yam_demos')\nfrom importlib import import_module as load\nf()",
                       "from importlib import import_module as load\ndef f(load=load): return load('check_yam_demos')",
                       "getattr(il, 'import_module')(target)", "pkgutil.resolve_name('check_yam_a:main')",
                       "def f(): load(target)\nfrom importlib import import_module as load\nf()", "__import__('checks', {}, {}, names)",
                       'load, other = importlib.import_module, print\nload("scripts.checks.check_yam_a")',
                       "load = importlib.import_module\nif dry: load = print\nload(target)", "go = il.import_module\ngo = go(target)",
                       "from runpy import run_module as r\nr('check_yam_a')", "def f():\n load = importlib.import_module\n load(name)",
                       "import importlib as il\nil.import_module('.check_yam_a', 'checks')", "p = partial(il.import_module)\np(target)",
                       'import runpy\nrunpy._run_module_as_main("scripts.checks.check_yam_demos")',
                       'wrapper.create_policy(config={"model":"scripts.checks.check_yam_demos:export_files"})',
                       "from runpy import run_path as run\nrun('checks/check_yam_a.py')", "f = getattr(il, 'import_module')\nf(target)",
                       "load = __import__\nload('checks', fromlist=['check_yam_a'])", "from importlib import import_module as read\ndef f(): read(x)",
                       "alias = il.import_module\nload = alias\nload(name)", "table = {'load': il.import_module}\ntable['load'](target)"):
            with self.assertRaises(AssertionError, msg=source):
                scan(WRAPPER, source, ())
        self.assertFalse(scan("scripts/test.py", "import helpers as check_yam_a\nfrom x import y as check_yam_b"))
        self.assertFalse(scan("scripts/test.py", "import_module('ok')\nsubprocess.run(['check_yam_a.py'])"))

    def test_changed_targets(self):
        for path, prefix in ((SETTINGS, 'raise ValueError("'), (WORKER, 'raise TypeError(f"'), (WORKER, 'parser.error("')):
            changed = (original := Path(path).read_text()).replace(prefix, prefix + "updated ")
            self.assertNotEqual(changed, original)
            self.assertEqual(scan(path, changed), scan(path, original))
        for path, before, after in ((SETTINGS, '"hang_mug_on_tree"', '"check_yam_a"'), (WORKER, "{specification}", "{other}"),
                                    (SETTINGS, "resolve_task_settings(task,", "resolve_task_settings(TASKS, task,"),
                                    (WORKER, '"--policy", required=True', '"--policy", default="scripts.checks.check_yam_demos:export_files"'),
                                    ("simscale/utils/jparse_ik.py", "m, n = J.shape", "n, m = J.shape"),
                                    (WORKER, "module_name)", "'check_yam_a')"), ("simscale/utils/replay.py", "joints[1:]", "joints[3]"),
                                    (SETTINGS, "TASKS = {", "TASKS = alias = {"),
                                    ("simscale/utils/jparse_ik.py", "return joint_pos + delta_joint_pos.unsqueeze(0)", "return joint_pos.squeeze(0)"),
                                    ("simscale/utils/replay.py", "if joints is None", "joints = joints.T\n            if joints is None"),
                                    (WORKER, "_factory(args.policy)", "_factory('check_yam_a:main')"),
                                    (WORKER, "policy = None", "args.policy = 'check_yam_a:main'"),
                                    (NUMERICS, "arrays[key] = value", "arrays[key] = value.T"),
                                    (WRAPPER, "specification = config", "config = {}\n    specification = config"),
                                    (MIMIC, "joint_limits = arm.", "joint_pos_des = joint_pos_des.flatten()\n        joint_limits = arm."),
                                    (NUMERICS, "arrays[key] =", "value = value.T\n        arrays[key] ="),
                                    (SETTINGS, "TASKS[task]", "TASKS[task]\n    TASKS.clear()"),
                                    (WORKER, "module_name,", "specification = 'check_yam_a:main'\n    module_name,"),
                                    (WORKER, "module = importlib", "module_name = 'bad'\n    module = importlib"),
                                    (SETTINGS, "TASKS[task]", "TASKS[task]\n    TASKS[task] = bad")):
            with self.assertRaises(AssertionError, msg=f"{path}: {before}"):
                scan(path, Path(path).read_text().replace(before, after))

    def test_exact_review(self):
        review = Review("scripts/test.py", "f", "q[0]", "initial sample")
        self.assertRaises(ValueError, Review, review.path, "f", "q[0]", " ")
        self.assertFalse(scan(review.path, "def f(): q[0]", (review,)))
        for path, reviews, cases in ((review.path, (review,), ("", "def f(): q[1]", "def g(): q[0]", "def f():\n q[0]\n q[0]")),
                                     (NUMERICS, (), ("q[0]", "actions[3,]", "arrays['q'][1]"))):
            for source in cases:
                with self.assertRaises(AssertionError, msg=source):
                    scan(path, source, reviews)
        self.assertEqual(scan(NUMERICS, "actions[0][1]", ()), scan(NUMERICS, "actions[0, 1]", ()))

    def test_shared_code(self):
        tracked = set(subprocess.check_output(["git", "ls-files", "-z"], text=True).split("\0"))
        paths = {path for path in tracked if shared(path, tracked)}
        self.assertLessEqual({r.path for r in REVIEWS}, paths)
        sites = {p: found for p in sorted(paths) if (found := scan(p, Path(p).read_bytes()))}
        self.assertEqual(set(sites), PENDING, {p: sites[p] for p in sites.keys() - PENDING})
