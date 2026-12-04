"""NeuralCore managed Kaggle notebook body. CONFIG and KIT are embedded by the server."""
import base64
import csv
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

def train(config, kit):
    inputs = Path(os.environ.get("NCRUN_INPUT", "/kaggle/input"))
    output = Path(os.environ.get("NCRUN_WORK", "/kaggle/working")) / "training.ncrun"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        jar = scratch / "neuralcore.jar"
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(kit))) as archive:
            jar.write_bytes(archive.read("neuralcore.jar"))
        if config["source"] == "dataset":
            # Kaggle supports both the legacy and resource-type mount layouts.
            relative = config.get("path", "")
            candidates = sorted(p for p in inputs.rglob("*.csv")
                                if not relative or p.relative_to(inputs).as_posix().endswith("/" + relative)
                                or p.relative_to(inputs).as_posix() == relative)
            if len(candidates) != 1:
                raise ValueError("Specify one CSV path within the attached dataset. Matched: " + str(len(candidates)))
            data = candidates[0]
        else:
            data = scratch / "input.csv"
            data.write_text(config["csv"], encoding="utf8")
        rows = scratch / "rows.csv"
        labels, examples = {}, []
        with data.open(encoding="utf-8-sig", newline="") as src, rows.open("w", newline="") as dst:
            reader, writer = csv.reader(src), csv.writer(dst)
            header = [s.strip() for s in next(reader, [])]
            if len(header) < 2 or len(set(header)) != len(header) or "" in header:
                raise ValueError("CSV needs unique column names and at least one feature.")
            target = header.index(config["target"] or header[-1])
            features = header[:target] + header[target + 1:]
            for line, values in enumerate(reader, 2):
                if not values:
                    continue
                if len(values) != len(header) or not values[target].strip():
                    raise ValueError(f"Missing label or wrong column count on row {line}.")
                label = values.pop(target)
                index = labels.setdefault(label, len(labels))
                x = list(map(float, values))
                if not all(map(math.isfinite, x)):
                    raise ValueError(f"Nonfinite feature on row {line}.")
                writer.writerow([*x, index])
                if len(examples) < 200:
                    examples.append((x, index))
        if len(labels) < 2:
            raise ValueError("Training requires at least two classes.")
        widths = [len(features), *config["hidden"], len(labels)]
        count = sum((a + 1) * b for a, b in zip(widths, widths[1:]))
        if count * (config["epochs"] + 1) * 26 > 60 * 1024**2:
            raise ValueError("Recording exceeds 64 MiB. Reduce the epochs or layer widths.")
        java = os.getenv("NCRUN_JAVA") or shutil.which("java")
        if not java:
            java = next((str(p) for p in Path("/usr/lib/jvm").glob("*/bin/java")), None)
        if not java:
            raise RuntimeError("This Kaggle image needs a Java 17 or newer runtime.")
        raw = scratch / "raw.ncrun"
        subprocess.run([java, "-cp", str(jar), "Save.KaggleTrain", str(rows), str(len(labels)),
                        ",".join(map(str, config["hidden"])), str(config["epochs"]),
                        str(config["batch"]), str(config["rate"]), str(raw)], check=True)
        run = json.loads(raw.read_text())
        run.update(name=config["name"], features=features, labels=list(labels),
                   examples=[dict(name=f"Row {i+1}", x=x, y=[int(j == c) for j in range(len(labels))])
                             for i, (x, c) in enumerate(examples)])
        with output.open("w", encoding="utf8") as f:
            json.dump(run, f, allow_nan=False, separators=(",", ":"))
        print(f"Recorded {len(run['frames'])} checkpoints in {output.name}.")

train(CONFIG, KIT)
