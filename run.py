#!/usr/bin/env python3
"""
Single entry point for every Drusen experiment in this repository.

    python run.py configs/unet-finetuned/cv.yaml              # run an experiment
    python run.py configs/unet-finetuned/cv.yaml --dry-run    # only show what would run

Each experiment is described by exactly one YAML file under ``configs/`` (see
``configs/README.md`` for the format and the list of experiments). This launcher

1. reads that file (following ``extends:`` to the shared base configs),
2. builds, for every step (and every fold of a cross-validation), the same
   ``CONFIG`` JSON the experiment scripts in ``experiments/`` have always read
   from the environment,
3. starts the step with exactly the same ``accelerate launch`` call as the
   former ``scripts/run.sh`` pipeline did,
4. moves/copies the step's outputs to the experiment's output directory
   (``collect:``) and, for cross-validation, aggregates the folds.

The training/inference code itself is unchanged: it still only sees the
``CONFIG`` and ``PROJECT_ROOT`` environment variables.

Path variables usable in a config as ``${NAME}``:

    PROJECT_ROOT     repository root          (env PROJECT_ROOT, default: this file's folder)
    DATA_ROOT        image data root          (env DATA_ROOT, default: /data)
    CHECKPOINT_ROOT  checkpoint/output root   (env CHECKPOINT_ROOT, default: /checkpoints/final-models)
    OUTPUT_DIR       the experiment's ``output_dir`` (resolved per fold)
    EXPERIMENT_PATH  PROJECT_ROOT + params.experiment_dir (where the scripts write checkpoints)
    FOLD             current fold index (cross-validation only)

The defaults are the paths inside the Docker container (see docker-compose.yml).
"""

import argparse
import copy
import datetime
import json
import os
import random
import re
import shutil
import subprocess
import sys

import yaml

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = ("train", "finetune", "inference", "explain")
TOP_LEVEL_KEYS = {"extends", "description", "results", "output_dir", "params", "steps", "cross_validation"}
STEP_KEYS = {"name", "script", "description", "params", "collect"}
COLLECT_KEYS = {"from", "to", "mode"}
CV_KEYS = {"k_folds", "params", "aggregate"}
AGGREGATE_KEYS = {"cv_root", "checkpoint_subdir", "summary_name", "predictions"}

# Experiment tracking credentials never live in a config file. They are read from
# the environment (same names and defaults as the former scripts/run.sh).
COMET_ENV = {
    "use_comet": ("USE_COMET", int),
    "comet_project_name": ("COMET_PROJECT_NAME", str),
    "comet_workspace": ("COMET_WORKSPACE", str),
    "comet_experiment_name": ("COMET_EXPERIMENT_NAME", str),
    "comet_api_key": ("COMET_API_KEY", str),
}

VAR_PATTERN = re.compile(r"\$\{([A-Z_]+)\}")


class ConfigError(Exception):
    pass


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def deep_merge(base, override):
    """Dicts are merged recursively, everything else (lists, scalars) is replaced."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path, _seen=None):
    path = os.path.abspath(path)
    _seen = _seen or []
    if path in _seen:
        raise ConfigError(f"Circular 'extends' chain: {' -> '.join(_seen + [path])}")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    unknown = set(cfg) - TOP_LEVEL_KEYS
    if unknown:
        raise ConfigError(f"{path}: unknown top-level key(s) {sorted(unknown)}; allowed: {sorted(TOP_LEVEL_KEYS)}")
    parent = cfg.pop("extends", None)
    if parent is None:
        return cfg
    parent_cfg = load_config(os.path.join(os.path.dirname(path), parent), _seen + [path])
    return deep_merge(parent_cfg, cfg)


def validate(cfg, path):
    if not isinstance(cfg.get("params"), dict):
        raise ConfigError(f"{path}: 'params' (the CONFIG passed to the experiment scripts) is missing")
    if "experiment_dir" not in cfg["params"]:
        raise ConfigError(f"{path}: params.experiment_dir is missing")
    if "output_dir" not in cfg:
        raise ConfigError(f"{path}: 'output_dir' is missing")
    steps = cfg.get("steps")
    if not steps:
        raise ConfigError(f"{path}: no 'steps' defined")
    names = set()
    for step in steps:
        unknown = set(step) - STEP_KEYS
        if unknown:
            raise ConfigError(f"{path}: step {step.get('name')!r} has unknown key(s) {sorted(unknown)}")
        if not step.get("name"):
            raise ConfigError(f"{path}: every step needs a 'name'")
        if step["name"] in names or step["name"] == "aggregate":
            raise ConfigError(f"{path}: step name {step['name']!r} is duplicated or reserved")
        names.add(step["name"])
        if step.get("script") not in SCRIPTS:
            raise ConfigError(f"{path}: step {step['name']!r}: script must be one of {SCRIPTS}")
        script_file = os.path.join(REPO_DIR, cfg["params"]["experiment_dir"].lstrip("/"), step["script"] + ".py")
        if not os.path.isfile(script_file):
            raise ConfigError(f"{path}: step {step['name']!r}: {script_file} does not exist")
        for item in step.get("collect", []) or []:
            unknown = set(item) - COLLECT_KEYS
            if unknown or "from" not in item or "to" not in item:
                raise ConfigError(f"{path}: step {step['name']!r}: collect entries need 'from' and 'to' (optional 'mode')")
            if item.get("mode", "move") not in ("move", "copy"):
                raise ConfigError(f"{path}: step {step['name']!r}: collect mode must be 'move' or 'copy'")
    cv = cfg.get("cross_validation")
    if cv is not None:
        unknown = set(cv) - CV_KEYS
        if unknown:
            raise ConfigError(f"{path}: cross_validation has unknown key(s) {sorted(unknown)}")
        if not isinstance(cv.get("k_folds"), int) or cv["k_folds"] < 1:
            raise ConfigError(f"{path}: cross_validation.k_folds must be a positive integer")
        agg = cv.get("aggregate")
        if agg is not None:
            unknown = set(agg) - AGGREGATE_KEYS
            if unknown or "cv_root" not in agg:
                raise ConfigError(f"{path}: cross_validation.aggregate needs 'cv_root' (optional 'checkpoint_subdir', 'summary_name', 'predictions')")


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #
def substitute(value, variables, where):
    if isinstance(value, str):
        def repl(match):
            name = match.group(1)
            if name not in variables:
                raise ConfigError(f"{where}: unknown variable ${{{name}}} (available: {sorted(variables)})")
            return str(variables[name])
        return VAR_PATTERN.sub(repl, value)
    if isinstance(value, list):
        return [substitute(v, variables, where) for v in value]
    if isinstance(value, dict):
        return {k: substitute(v, variables, where) for k, v in value.items()}
    return value


def parse_override(text):
    if "=" not in text:
        raise ConfigError(f"--set expects key=value, got {text!r}")
    key, raw = text.split("=", 1)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key.strip(), value


def base_variables(env):
    return {
        "PROJECT_ROOT": env.get("PROJECT_ROOT", REPO_DIR),
        "DATA_ROOT": env.get("DATA_ROOT", "/data"),
        "CHECKPOINT_ROOT": env.get("CHECKPOINT_ROOT", "/checkpoints/final-models"),
    }


def build_plan(config_path, env=None, steps=None, folds=None, overrides=None):
    """Return the ordered list of actions an experiment consists of.

    Each action is a dict with 'kind' in {'launch', 'collect', 'aggregate'}.
    Nothing is executed here, so the plan can be inspected (--dry-run) or
    compared against the configurations recorded in the result logs.
    """
    env = dict(os.environ if env is None else env)
    cfg = load_config(config_path)
    validate(cfg, config_path)
    overrides = overrides or {}

    all_steps = [s["name"] for s in cfg["steps"]]
    cv = cfg.get("cross_validation")
    selectable = all_steps + (["aggregate"] if cv and cv.get("aggregate") else [])
    selected = selectable if steps is None else steps
    for name in selected:
        if name not in selectable:
            raise ConfigError(f"Unknown step {name!r}; this experiment has: {selectable}")

    if cv:
        fold_list = list(range(cv["k_folds"])) if folds is None else folds
        for fold in fold_list:
            if not 0 <= fold < cv["k_folds"]:
                raise ConfigError(f"Fold {fold} out of range (k_folds={cv['k_folds']})")
    else:
        if folds is not None:
            raise ConfigError("--folds/--start-fold only apply to cross-validation experiments")
        fold_list = [None]

    plan = []
    for fold in fold_list:
        variables = base_variables(env)
        if fold is not None:
            variables["FOLD"] = fold
        where = f"{config_path} (fold {fold})" if fold is not None else config_path
        variables["OUTPUT_DIR"] = substitute(cfg["output_dir"], variables, where)
        experiment_dir = substitute(cfg["params"]["experiment_dir"], variables, where)
        variables["EXPERIMENT_PATH"] = f"{variables['PROJECT_ROOT']}{experiment_dir}"

        for step in cfg["steps"]:
            if step["name"] not in selected:
                continue
            params = copy.deepcopy(cfg["params"])
            if fold is not None:
                params = deep_merge(params, cv.get("params") or {})
            params = deep_merge(params, step.get("params") or {})
            for key, value in overrides.items():
                if key not in params:
                    raise ConfigError(f"--set {key}: not a parameter of this experiment")
                params[key] = value
            for key, (var, cast) in COMET_ENV.items():
                if key in params and var in env:
                    params[key] = cast(env[var])
            params = substitute(params, variables, f"{where}, step {step['name']!r}")

            script_path = f"{variables['PROJECT_ROOT']}{params['experiment_dir']}/{step['script']}.py"
            plan.append({
                "kind": "launch",
                "step": step["name"],
                "fold": fold,
                "script": step["script"],
                "script_path": script_path,
                "output_dir": variables["OUTPUT_DIR"],
                "project_root": variables["PROJECT_ROOT"],
                "config": params,
            })
            for item in step.get("collect", []) or []:
                plan.append({
                    "kind": "collect",
                    "step": step["name"],
                    "fold": fold,
                    "mode": item.get("mode", "move"),
                    "from": substitute(item["from"], variables, where),
                    "to": substitute(item["to"], variables, where),
                })

    if cv and cv.get("aggregate") and "aggregate" in selected:
        variables = base_variables(env)
        agg = cv["aggregate"]
        plan.append({
            "kind": "aggregate",
            "step": "aggregate",
            "fold": None,
            "project_root": variables["PROJECT_ROOT"],
            "cv_root": substitute(agg["cv_root"], variables, config_path),
            "k_folds": cv["k_folds"],
            "checkpoint_subdir": agg.get("checkpoint_subdir", "best_checkpoint"),
            "summary_name": agg.get("summary_name"),
            "predictions": agg.get("predictions"),
        })
    return plan


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
def accelerate_command(action):
    # Identical to the former scripts/{unet,baseline-classifier}/*.sh invocation.
    port = random.randint(1025, 65535)
    return [
        "accelerate", "launch",
        f"--main-process-port={port}",
        "--num-machines=1",
        "--num-processes=1",
        "--mixed_precision=fp16",
        action["script_path"],
    ]


def git_state():
    try:
        commit = subprocess.check_output(["git", "-C", REPO_DIR, "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", REPO_DIR, "status", "--porcelain"], text=True,
                                             stderr=subprocess.DEVNULL).strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


def label(action):
    fold = f" [fold {action['fold']}]" if action["fold"] is not None else ""
    return f"{action['step']}{fold}"


def remove(path):
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.remove(path)


def do_collect(action):
    src, dst = action["from"], action["to"]
    if not os.path.lexists(src):
        raise SystemExit(f"Step {label(action)}: expected output {src} does not exist — aborting.")
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    # Replace an existing target (e.g. from an earlier, interrupted attempt)
    # instead of nesting into it — same behaviour as the former `rm -rf` + `mv -T`.
    remove(dst)
    if action["mode"] == "move":
        shutil.move(src, dst)
    elif os.path.isdir(src):
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    print(f"{action['mode']}: {src} -> {dst}")


def write_manifest(action, config_path, commit, dirty, overrides):
    os.makedirs(action["output_dir"], exist_ok=True)
    record = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "experiment_config": os.path.relpath(os.path.abspath(config_path), REPO_DIR),
        "git_commit": commit,
        "git_dirty": dirty,
        "overrides": overrides,
        "step": action["step"],
        "fold": action["fold"],
        "script": action["script_path"],
        "config": action["config"],
    }
    with open(os.path.join(action["output_dir"], "run_manifest.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")


def execute(plan, config_path, overrides):
    commit, dirty = git_state()
    if dirty:
        print("WARNING: the repository has uncommitted changes; the run manifest records this.")
    for action in plan:
        if action["kind"] == "launch":
            print(f"\n=== {label(action)}: {action['script']}.py ===", flush=True)
            write_manifest(action, config_path, commit, dirty, overrides)
            env = dict(os.environ)
            env["PROJECT_ROOT"] = action["project_root"]
            env["CONFIG"] = json.dumps(action["config"], indent=2)
            print(env["CONFIG"], flush=True)
            result = subprocess.run(accelerate_command(action), env=env)
            if result.returncode != 0:
                raise SystemExit(f"Step {label(action)} failed (exit {result.returncode}) — aborting.")
        elif action["kind"] == "collect":
            do_collect(action)
        elif action["kind"] == "aggregate":
            print(f"\n=== aggregate: {action['k_folds']} folds in {action['cv_root']} ===", flush=True)
            cmd = [sys.executable,
                   os.path.join(action["project_root"], "results", "general-scripts", "aggregate_cv_results.py"),
                   "--cv-root", action["cv_root"], "--k-folds", str(action["k_folds"]),
                   "--checkpoint-subdir", action["checkpoint_subdir"]]
            if action.get("predictions"):
                cmd += ["--predictions", action["predictions"]]
            result = subprocess.run(cmd)
            if result.returncode != 0:
                raise SystemExit(f"Aggregation failed (exit {result.returncode}).")
            if action["summary_name"]:
                src = os.path.join(action["cv_root"], "cv_summary.json")
                dst = os.path.join(action["cv_root"], action["summary_name"])
                shutil.copy2(src, dst)
                print(f"copy: {src} -> {dst}")


def print_plan(plan):
    for action in plan:
        if action["kind"] == "launch":
            print(f"\n=== {label(action)}: accelerate launch ... {action['script_path']}")
            print(f"PROJECT_ROOT={action['project_root']}")
            print("CONFIG=" + json.dumps(action["config"], indent=2))
        elif action["kind"] == "collect":
            print(f"--- {label(action)}: {action['mode']} {action['from']} -> {action['to']}")
        else:
            print(f"\n=== aggregate: {action['k_folds']} folds from {action['cv_root']}/fold*/"
                  f"{action['checkpoint_subdir']}/inference_result.json"
                  + (f" -> {action['summary_name']}" if action["summary_name"] else ""))
            if action.get("predictions"):
                print(f"    and fold*/{action['predictions']} -> cv_{os.path.basename(action['predictions'])}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run one experiment defined by a YAML file in configs/ (see configs/README.md).")
    parser.add_argument("config", help="Experiment config, e.g. configs/unet-finetuned/cv.yaml")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print every step's CONFIG and file operations without running anything.")
    parser.add_argument("--steps", help="Comma-separated step names to run (default: all, in config order). "
                                        "'aggregate' selects the cross-validation aggregation.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--folds", help="Cross-validation only: comma-separated folds to run (default: all).")
    group.add_argument("--start-fold", type=int,
                       help="Cross-validation only: resume at this fold (earlier folds are skipped).")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a CONFIG parameter (value parsed as JSON). Deviates from the "
                             "published configuration — recorded in the run manifest.")
    args = parser.parse_args(argv)

    try:
        cv_k = (load_config(args.config).get("cross_validation") or {}).get("k_folds")
        folds = None
        if args.folds:
            folds = [int(f) for f in args.folds.split(",")]
        elif args.start_fold is not None:
            if cv_k is None:
                raise ConfigError("--start-fold only applies to cross-validation experiments")
            folds = list(range(args.start_fold, cv_k))
        steps = args.steps.split(",") if args.steps else None
        overrides = dict(parse_override(s) for s in args.set)
        plan = build_plan(args.config, steps=steps, folds=folds, overrides=overrides)
    except (ConfigError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    if overrides:
        print(f"WARNING: overriding {overrides} — this run deviates from {args.config}.")
    if args.dry_run:
        print_plan(plan)
        return
    execute(plan, args.config, overrides)


if __name__ == "__main__":
    main()
