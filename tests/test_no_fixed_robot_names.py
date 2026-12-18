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
    Review(SETTINGS, "resolve_task_settings", "importlib.import_module(f'simscale.envs.tasks.{stem}_manager_cfg')", "stem comes from the three fixed task names"),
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

def fixed_index_rank(node, aliases):
    items = []
    while isinstance(node, ast.Subscript) and not string_key(node.slice):
        items[:0] = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        node = node.value
    root = ast.unparse(node)
    text = root + " " + " ".join(aliases.get(n.id, "") for n in ast.walk(node) if isinstance(n, ast.Name))
    body, column = BODIES.search(text), COLUMNS.search(text)
    if not items or not (body or column) or root.endswith(".shape") or all(v.endswith(".shape") for v in aliases.get(root, "").split(" ")):
        return 0
    limits = "limits" in text
    first = 0 if re.search(r"""(?<!['"])\](?: |$)""", aliases.get(root, "")) else 1
    selected = items[first:-1] if body or limits else []
    pose = not column and ast.unparse(items[-1]) in (":3", "0:3", "3:", "3:7")
    if (len(items) == 1 or not limits) and not pose:
        selected.append(items[-1])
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
    modules = {"importlib", "runpy", "builtins", "pkgutil", "__builtins__", "__main__"}
    known = LOADERS | modules | {"vars", "getattr"}
    names, assignments = {name: {name} for name in known}, []
    shadowed, owners = set(), {}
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
                source = "__main__" if full == module else item.name
                if base == module or source in known:
                    assignments.extend((p + alias, ast.Name(source)) for p in prefixes)
        if isinstance(node, ast.Assign):
            assignments.extend((p + t.id, node.value) for t in node.targets if isinstance(t, ast.Name) for p in prefixes)
        for child in ast.iter_child_nodes(node):
            collect(child, scope)

    def symbol(node):
        callee = symbol(node.func) if isinstance(node, ast.Call) else set()
        match node:
            case ast.Call(args=[obj, ast.Constant(value=str(key)), *_]) if "getattr" in callee:
                return symbol(ast.Attribute(obj, key, ast.Load()))
            case ast.Subscript(value=ast.Attribute(attr="modules"), slice=key) if getattr(key, "value", module) in (module, "__main__"):
                return {"__main__"}
            case ast.Call(args=[owner, *_]) | ast.Subscript(value=owner) | ast.Attribute(value=owner, attr="__dict__"):
                if (not isinstance(node, ast.Call) or callee & {"getattr", "vars"}) and symbol(owner) & modules:
                    raise AssertionError(f"Indirect loader {ast.unparse(node)}")
            case ast.Attribute(value=obj, attr=key):
                if "__main__" in symbol(obj) or ast.unparse(obj).split(".")[-1] == module.split(".")[-1]:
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
    return symbol

def root_body(node, aliases):
    if isinstance(node, ast.Name):
        return "'arm'" in aliases.get(node.id, "").split()
    parts = ast.iter_child_nodes(node) if isinstance(node, (ast.JoinedStr, ast.FormattedValue)) else getattr(node, "elts", ())
    parts = (node.body, node.orelse) if isinstance(node, ast.IfExp) else parts
    return getattr(node, "value", None) == "arm" or any(root_body(p, aliases) for p in parts)

def bind(target, value, aliases, *, merge=False, inputs=None):
    inputs = aliases.copy() if inputs is None else inputs
    if isinstance(value, ast.IfExp):
        bind(target, value.body, aliases, merge=merge, inputs=inputs)
        bind(target, value.orelse, aliases, merge=True, inputs=inputs)
    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
        for name, item in zip(target.elts, value.elts):
            bind(name, item, aliases, merge=merge, inputs=inputs)
    elif isinstance(target, ast.Name):
        prior = aliases.get(target.id, "") if merge else ""
        name = ""
        match value:
            case ast.Dict(keys=keys, values=values):
                sources = (ast.unparse(v) for k, v in zip(keys, values) if k is None or isinstance(v, (ast.Attribute, ast.Subscript)))
                mapping = target.id != "body" or not keys or not all(isinstance(v, ast.Constant) for v in values)
                origins = [target.id if mapping else "", *(inputs.get(s, s) for s in sources)]
                name = "{}" if words("cfg|config").search(target.id) else next((s for s in origins if BODY_LOOKUP.search(s)), "{}")
            case ast.Name() | ast.Attribute() | ast.Subscript() | ast.Constant(value="arm"):
                name = ast.unparse(value)
            case ast.Call(func=ast.Attribute(value=owner, attr="clone" | "detach" | "copy")):
                name = ast.unparse(value.args[0] if value.args and ast.unparse(owner) in ("torch", "copy", "np", "numpy") else owner)
            case ast.Call(func=ast.Attribute(attr="get"), args=[(ast.Constant() | ast.JoinedStr()) as key, *_]):
                name = f"[{ast.unparse(key)}]"
        source = name if isinstance(value, ast.Dict) or BODIES.search(name) or COLUMNS.search(name) else re.sub(
            r"^\w+", lambda m: inputs.get(m[0]) or m[0], name)
        aliases[target.id] = (prior + " " + source).strip()

def scan(path, source, reviews=REVIEWS):
    expected = [(r.function, r.expression) for r in reviews if r.path == path]
    symbol = loader_symbols(path, tree := ast.parse(source, path))
    seen, sites, deferred = Counter(), [], [(tree, {})]

    def visit(node, aliases, function="", parent=None, ignore_width=False):
        if isinstance(node, (*SCOPES, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            aliases, function = aliases.copy(), getattr(node, "name", function)
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            target, iterable = node.target, node.iter
            match iterable, getattr(target, "elts", ()):
                case ast.Call(func=ast.Name(id="enumerate"), args=[items, *_]), [_, row]:
                    target, iterable = row, items
            for i, item in enumerate(getattr(iterable, "elts", [iterable])):
                bind(target, item, aliases, merge=i > 0)
        if isinstance(node, ast.withitem) and node.optional_vars:
            bind(node.optional_vars, node.context_expr, aliases)
        if isinstance(node, ast.arg):
            aliases.pop(node.arg, None)
        targets = ()
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            ignore_width |= parent is tree and len(targets) == 1 and (path, ast.unparse(targets[0])) in NOT_WIDTHS
        ignore_width |= isinstance(node, ast.keyword) and node.arg in ("num_envs", "figsize", "eef_subtask_constraint_tuple")
        ignore_width |= isinstance(parent, ast.Slice) and parent.upper is node and ast.unparse(parent) == "3:7"
        loaders = symbol(node) & LOADERS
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
            names = [n.id for n in ast.walk(target) if isinstance(n, ast.Name) and not root_body(n, aliases)]
            lookup = " ".join([*(k for k in names if k.endswith("_names") or not re.search(r"""\[['"]|\{\}""", aliases.get(k, ""))),
                               *(aliases.get(k, "") for k in names),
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
        if isinstance(node, ast.If):
            visit(node.test, aliases, function, node)
            alternate = aliases.copy()
            for statement in node.body + node.orelse:
                visit(statement, alternate if statement in node.orelse else aliases, function, node)
            for name, other in alternate.items():
                if other != (value := aliases.get(name, "")):
                    aliases[name] = (value + " " + other).strip()
            return
        for child in sorted(ast.iter_child_nodes(node), key=lambda n: (type(n) != ast.comprehension, type(n) in (*SCOPES, ast.arg))):
            if isinstance(child, ast.Lambda) and getattr(node, "func", None) is not child:
                deferred.append((child, aliases, function, node, ignore_width))
            else:
                visit(child, aliases, function, node, ignore_width)
        for target in targets:
            bind(target, node.value, aliases)

    for scope in deferred:
        visit(*scope)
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

    def test_sites(self):
        for source in ('r = "arm"\nrobot.body_names.index(r)', 'obs[f"{side}_joint_pos"][:, 2]', 'robot.body_names.index(f"arm")', "q[3]", "kp[5]", "size = 6",
                       'body_indices = {"arm": 0}\nbody_indices["arm"]', 'frames = {"arm": robot.bodies[0]}\nframes["arm"]', "x = torch.clone(q)\nx[3]",
                       "x = copy.copy(actions)\nx[3]", "actions[7]", *(f"x = arm.data.joint_pos.torch.{op}()\nx[:, 2]" for op in ("clone", "detach", "copy")),
                       '"joint" + ("" + str(i))', 'body_ids = {**robot.body_ids}\nbody_ids["arm"]', "actions = data\nrow = actions[i]\nrow[2]", "q[3]['k']",
                       'link_names.index("arm")', 'ids = {**robot.body_ids}\nids["arm"]', 'body_ids = {"arm": 1}\nbody_ids["arm"]', "r.right_arm",
                       'root = "arm"\nroot in robot.body_names', 'ids = robot.body_ids\nd = {**ids}\nd["arm"]', 'robot.body_ids["arm"]', 'side + "_arm"',
                       'bodies = {}\nfor b in robot.bodies: bodies[b.name] = b\nbodies["arm"]', 'bodies = {"arm": robot.bodies[0]}\nbodies["arm"]',
                       'bodies = cfg["bodies"]\nbodies = {"arm": 0}\nbodies["arm"]', 'body_ids = {"arm": 1}\nids = body_ids\nids["arm"]', 'f"LeftArm/{key}"',
                       'body_by_name = {b.name: b}\nbody_by_name["arm"]', '("a" + ("b" + "joint")) + str(i)', """robot.body_names.index(f"{'arm'}")""",
                       's=robot.body_names\ns.index("arm")', "row = arm.data.body_pose_w.torch[env_id]\nrow[2, :3]", 'x = obs.get(f"{side}_joint_pos")\nx[3]',
                       'for i, row in enumerate(episode.data["actions"]): fixed = row[2]', 'body_names = cfg.get("body_names", [])\nbody_names.index("arm")',
                       'robot.body_names.index("arm" if use_root else other)', "x = actions\nx: list\nx[2]", "x = actions\n(lambda: x[2])()\nx = []",
                       "row = arm.data.joint_pos_limits.torch[env_id]\nrow[2, 0]", 'robot.body_names.index("arm")', 'robot.find_bodies(["arm"])',
                       '"arm" in robot.body_names', "actions = get_actions()\nx = actions\nx[:, 2]", 'robot.find_bodies(name_keys=["arm"])', 'f"link_{i}"',
                       'prefix + "joint" + str(i)', "x, y = actions, other\nx[:, 2]", "np.r_[1, 2, -3, 4, 5, 0]", "actions[0][1]", "q = other\nq[-1]",
                       'SceneEntityCfg("x", body_names=["arm"])', "x = r.joint_pos\ny = x\ny[-1]", "a = body_pose_w\na[:, 2, :3]", "(x := actions)\nx[3]",
                       "v = actions\ndef f(): return v[3]", "[x[1] for x in actions]", "x = actions\n[x for x in rows]\nx[1]", "for x in actions: x[0]",
                       "v = actions\nrow = v[i]\nrow[2]", "x = actions\nlambda x: x\nx[2]", "for x in (q, kp): x[3]", '"abc_joint1"', "actions[limits][2]",
                       "with actions as x: x[3]", "class C:\n def f(self): return x[3]\nx = actions", "q = other\nv = q\nv[3]", "values[6:7]",
                       "x = actions if flag else q\nx[1]", "joint_pos_limits[:, 1, :]", "x = actions\nif replace: x = other\nelse: y = x[1]",
                       "joint_vel[:, :3]", "actions[:, :-1]", "x = actions\nif replace: x = other\ny = x[1]", "actions[0, 2]['x']",
                       "x = actions\nx, y = other, x\ny[:, 2]", "x = actions if flag else actions.shape\nx[2]"):
            self.assertTrue(scan("scripts/test.py", source), source)
        for source in ('body = {"arm": 1}\nbody["arm"]', 'from importlib import import_module as load\nload("math")\nnp.load(path)', "model.eval()", '"arm"',
                       'body_cfg = {"arm": robot.body_names}\nbody_cfg["arm"]', "counts = {key: actions.shape[0]}\ncounts[0]", "d = {k: q}\nd[0]", "v[3:7]",
                       'body_key = "arm"\nbody_key in cfg', 'cfg["body"]["arm"]', 'body_sensor_ids = cfg["sensor_ids"]\nbody_sensor_ids["arm"]', '"xjoint1"',
                       *(f"import numpy as np\nclass Mod:\n from importlib import import_module as load\n{extra}np.load(path)"
                         for extra in ("", "def unrelated(np): return np\n", "def unrelated(): np = None\n")),
                       "joint_pos_limits[:, joint, 0]", 'b = cfg["body"]\nb["arm"]', 'body_cfg = {"arm": 1}\nbody_cfg["arm"]', "q[()]", 'nobody("arm")',
                       "class C:\n def f(self):\n  from runpy import run_path as load\nobj.load(path)", 'cfg.get("body", {}).get("arm")', '{"arm": "key"}',
                       'cfg = {"body": {"arm": 1}}\nbody = cfg.get("body", {})\nbody["arm"]', 'cfg = {"body": {"arm": 1}}\nbody = cfg["body"]\nbody["arm"]',
                       'importlib.import_module("my_check_yam_tools")', "fn(num_envs=(n := 6))", "f(num_envs=6, figsize=(12, 7))", "q.shape[0]",
                       'robot.find_bodies(cfg["arm"])', "body_pose_w[:, i, 3:7]", "actions[0, i]", "body_pos.shape[0][1]", "[x for x in actions]\nx[1]",
                       "x = actions\nx = list()\nx[2]", "load = il.import_module\nload('math')", "x = actions\ndef f(x): return x[2]",
                       "def f(): x = actions\ndef g(): x[2]"):
            self.assertFalse(scan("scripts/test.py", source), source)

    def test_loads_even_in_pending(self):
        with self.assertRaises(AssertionError):
            scan("simscale/evaluation/__init__.py", 'from runpy import run_path as run\nfrom .. import evaluation as m\nm.run("check_yam_a.py")')
        for source in ('import runpy\nfrom builtins import getattr as get\nget(runpy, "run_path")("check_yam_a.py")', "f(il.import_module)",
                       'from runpy import run_path as run\nfrom .. import evaluation as ev\nev.yam_policy_wrapper.run("check_yam_a.py")',
                       "import importlib as load\nload = load.import_module\nload('scripts.checks.check_yam_demos')", "from . import check_yam_a",
                       *(f"class Mod:\n from importlib import import_module as load\n{call}('check_yam_demos')"
                         for call in ("Mod.load", " load", " f = load\nMod.f", "Mod().load", "A = Mod\nA.load", "m = Mod()\nm.load",
                                      "def f(): import math as m\nm = Mod\nm.load", "import math as m\ndef f(m): m.load", "import x\ndef f(x):\n def g(): x.load",
                                      " def f(self): self.load", " @classmethod\n def f(cls): cls.load", "class B(Mod): pass\nB.load")),
                       'from runpy import run_path as run\nfrom .yam_policy_wrapper import run as r\nr("check_yam_a.py")', "__builtins__['__import__'](t)",
                       "class C:\n if x: from runpy import run_path as load\nC.load(path)", "loader.exec_module(m)", "from ..checks import check_yam_a",
                       *(f'from runpy import run_path as run\n{owner}.run("check_yam_a.py")'
                         for owner in ('import sys\nsys.modules["simscale.evaluation.yam_policy_wrapper"]', "import sys\nsys.modules[__name__]",
                                       "import simscale.evaluation.yam_policy_wrapper as m\nm", "from . import yam_policy_wrapper as m\nm",
                                       "from simscale.evaluation import yam_policy_wrapper as m\nm", "import __main__ as mod\nmod")),
                       "class C:\n class D:\n  from runpy import run_path as load\nC.D.load(path)", "import scripts.checks.check_yam_a as c",
                       "import importlib\nload = vars(importlib)['import_module']\nload('check_yam_demos')", "exec('import check_yam_a')",
                       "from simscale.evaluation.worker import _factory\n_factory('scripts.checks.check_yam_demos:export_files')", "create_policy(config={})",
                       "importlib.__dict__['import_module']('scripts.checks.check_yam_a')", "getattr(importlib, 'import_' + 'module')(target)",
                       "if X:\n def f(): load(target)\nfrom importlib import import_module as load", "import_module('check_' + 'yam_a')",
                       "from importlib import import_module as f\nif dry: from builtins import print as f\nf(target)", "spec_from_file_location('ok', path)",
                       "f = lambda: load('check_yam_demos')\nfrom importlib import import_module as load\nf()", "eval(\"__import__('check_yam_a')\")",
                       "from importlib import import_module as load\ndef f(load=load): return load('check_yam_demos')", "getattr(il, 'import_module')(target)",
                       "def f(): load(target)\nfrom importlib import import_module as load\nf()", "pkgutil.resolve_name('check_yam_a:main')",
                       'load, other = importlib.import_module, print\nload("scripts.checks.check_yam_a")', "__import__('checks', {}, {}, names)",
                       "load = importlib.import_module\nif dry: load = print\nload(target)", "from runpy import run_module as r\nr('check_yam_a')",
                       "import importlib as il\nil.import_module('.check_yam_a', 'checks')", "go = il.import_module\ngo = go(target)",
                       'import runpy\nrunpy._run_module_as_main("scripts.checks.check_yam_demos")', "def f():\n load = importlib.import_module\n load(name)",
                       'wrapper.create_policy(config={"model":"scripts.checks.check_yam_demos:export_files"})', "p = partial(il.import_module)\np(target)",
                       "from runpy import run_path as run\nrun('checks/check_yam_a.py')", "load = __import__\nload('checks', fromlist=['check_yam_a'])",
                       "from importlib import import_module as read\ndef f(): read(x)", "alias = il.import_module\nload = alias\nload(name)",
                       "table = {'load': il.import_module}\ntable['load'](target)", "f = getattr(il, 'import_module')\nf(target)"):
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
                                    ("simscale/utils/jparse_ik.py", "m, n = J.shape", "n, m = J.shape"), (WORKER, "module_name)", "'check_yam_a')"),
                                    ("simscale/utils/replay.py", "joints[1:]", "joints[3]"), (SETTINGS, "TASKS = {", "TASKS = alias = {"),
                                    ("simscale/utils/jparse_ik.py", "return joint_pos + delta_joint_pos.unsqueeze(0)", "return joint_pos.squeeze(0)"),
                                    ("simscale/utils/replay.py", "if joints is None", "joints = joints.T\n            if joints is None"),
                                    (WORKER, "_factory(args.policy)", "_factory('check_yam_a:main')"),
                                    (WORKER, "policy = None", "args.policy = 'check_yam_a:main'"), (NUMERICS, "arrays[key] = value", "arrays[key] = value.T"),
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
