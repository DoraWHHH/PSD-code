"""Compute per-task and pooled composite scores from paired metric files."""
import json
import sys
from statistics import mean
from pathlib import Path


def compute(table):
    methods = list(table)
    if len(methods) < 2:
        raise ValueError("Provide at least two methods")
    tasks = set(table[methods[0]])
    if not tasks or any(set(t) != tasks for t in table.values()):
        raise ValueError("Every method must have the same task set")
    output = {m:{} for m in methods}
    for task in sorted(tasks):
        p = {"LaMP_1":["accuracy","f1"],"LaMP_2M":["accuracy","f1"],
             "LaMP_2N":["accuracy","f1"],"LaMP_3":["MAE","RMSE"]}.get(task,["rouge-1","rouge-L"])
        scores = {m:[] for m in methods}
        for axis, keys in (("P",p),("F",["rouge-1","rouge-L"])):
            for key in keys:
                values = {m:table[m][task][axis][key] for m in methods}
                low, high = min(values.values()), max(values.values())
                for m,v in values.items():
                    gain = high-v if key in ("MAE","RMSE") else v-low
                    scores[m].append(gain/(high-low+1e-12))
        for m in methods:
            output[m][task] = mean(scores[m])
    for rows in output.values():
        rows["Avg. Comp"] = mean(rows.values())
    return output


if __name__ == "__main__":
    manifest = Path(sys.argv[1])
    data = {}
    for method, files in json.loads(manifest.read_text()).items():
        records = [json.loads((manifest.parent / path).read_text()) for path in files]
        data[method] = {row["task"]:row for row in records}
        if len(data[method]) != len(records):
            raise ValueError("Duplicate task")
    print(json.dumps(compute(data), indent=2))
