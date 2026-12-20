"""
Read the values plotted in the result figures directly from the archived files
in results/ (training logs, inference JSONs, uncertainty predictions), so that
no number in a figure is transcribed by hand.

Training-log format (console output of experiments/*/train.py / finetune.py):

    Epoch 25/500: 21.4 s. | train_loss: 0.000287 | mem_...     one line per epoch
    {'accuracy': tensor(0.6111, device='cuda:0')}              validation metrics,
    {'f1': tensor(0.6316, device='cuda:0')}                    one line each, printed
    ...                                                        after the epoch they belong to
    === Fold 3/9: Finetuning ===                               cross-validation logs only

The test-set evaluation that the cross-validation runs print after each fold
("=== Fold i: Running inference ..." followed by a list
"[{'accuracy': 0.6667}, ...]") has a different format and is not read here;
the per-fold test results come from the inference JSONs / CV summaries.
"""

import glob
import json
import os
import re
from collections import OrderedDict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_EPOCH_RE = re.compile(r"^Epoch (\d+)/(\d+): .*\| train_loss: ([0-9.eE+-]+)")
_METRIC_RE = re.compile(r"^\{'(\w+)': tensor\(([0-9.eE+-]+)")
_FOLD_TRAIN_RE = re.compile(r"^=== Fold (\d+)/\d+: (?!Archiving|Running)")
_FOLD_OTHER_RE = re.compile(r"^=== Fold (\d+): ")


def repo_path(*parts):
    """Absolute path of a file given relative to the repository root."""
    return os.path.join(REPO_ROOT, *parts)


def parse_training_log(path):
    """
    Parse a training log.

    Returns an OrderedDict  fold -> {"train_loss": {epoch: loss},
                                     "metrics": {epoch: {metric: value}}}
    with fold = None for a single (hold-out) run. Epochs are the 0-indexed
    epochs printed in the log, so the last evaluation of a 500-epoch run is
    at epoch 499.
    """
    runs = OrderedDict()
    fold = None
    in_training = True          # False while a CV log is in its per-fold inference part
    epoch = None

    def run(f):
        return runs.setdefault(f, {"train_loss": OrderedDict(), "metrics": OrderedDict()})

    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            m = _FOLD_TRAIN_RE.match(line)
            if m:
                fold, in_training, epoch = int(m.group(1)), True, None
                continue
            if _FOLD_OTHER_RE.match(line):
                in_training = False
                continue
            if not in_training:
                continue
            m = _EPOCH_RE.match(line)
            if m:
                epoch = int(m.group(1))
                run(fold)["train_loss"][epoch] = float(m.group(3))
                continue
            m = _METRIC_RE.match(line)
            if m:
                if epoch is None:
                    raise ValueError(f"{path}: metric line before the first epoch line: {line}")
                run(fold)["metrics"].setdefault(epoch, OrderedDict())[m.group(1)] = float(m.group(2))
    if not runs:
        raise ValueError(f"{path}: no training epochs found")
    return runs


def metric_series(run, metric):
    """(epochs, values) of one validation metric of a parsed run."""
    points = [(e, m[metric]) for e, m in run["metrics"].items() if metric in m]
    return [e for e, _ in points], [v for _, v in points]


def load_inference_sweep(directory):
    """
    {N: metrics} from the inference_result_n{N}.json files of a directory
    (N = number of Monte-Carlo evaluations per class), sorted by N.
    """
    results = {}
    for path in glob.glob(os.path.join(directory, "inference_result_n*.json")):
        m = re.search(r"inference_result_n(\d+)\.json$", os.path.basename(path))
        if not m:
            continue
        with open(path) as fh:
            data = json.load(fh)
        results[int(m.group(1))] = data.get("results", data)  # some files nest the metrics
    if not results:
        raise FileNotFoundError(f"No inference_result_n*.json in {directory}")
    return OrderedDict(sorted(results.items()))


def load_json(path):
    with open(path) as fh:
        return json.load(fh)
