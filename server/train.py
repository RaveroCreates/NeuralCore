"""NeuralCore managed Kaggle notebook. CONFIG and Java sources are embedded by the server."""
import base64
import hashlib
import random
import time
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

def train(config, source, expected_sha, git_commit):
    inputs = Path(os.environ.get("NCRUN_INPUT", "/kaggle/input"))
    output = Path(os.environ.get("NCRUN_WORK", "/kaggle/working")) / "training.ncrun"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        source_bytes = base64.b64decode(source)
        source_sha = hashlib.sha256(source_bytes).hexdigest()
        if source_sha != expected_sha:
            raise RuntimeError("NeuralCore source integrity check failed.")
        java_sources = json.loads(source_bytes)
        source_root = scratch / "source"
        classes_dir = scratch / "classes"
        classes_dir.mkdir()
        for filename, content in java_sources.items():
            p = source_root / filename
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf8")
        studio = config.get("studio")
        properties = scratch / "studio.properties"
        if studio:
            values = {k: studio[k] for k in ("loss","schedule","stepSize","factor","decay","power","workers","checkpoint")}
            for i, layer in enumerate(studio["layers"]):
                values.update({f"layer.{i}.{key}": layer[key] for key in ("activation","weight","bias","biasValue")})
            values.update({f"output.{key}": studio["output"][key] for key in ("activation","weight","bias","biasValue")})
            properties.write_text("\n".join(f"{k}={v}" for k,v in values.items()) + "\n", encoding="ascii")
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
        if studio and studio["shuffle"]:
            order = rows.read_text().splitlines()
            random.Random(studio["dataSeed"]).shuffle(order)
            rows.write_text("\n".join(order) + "\n")
        widths = [len(features), *config["hidden"], len(labels)]
        count = sum((a + 1) * b for a, b in zip(widths, widths[1:]))
        checkpoint = studio["checkpoint"] if studio else 1
        frames = 1 + math.ceil(config["epochs"] / checkpoint)
        if count * frames * 26 > 60 * 1024**2:
            raise ValueError("Recording exceeds 64 MiB. Reduce the epochs or layer widths.")
        java = os.getenv("NCRUN_JAVA") or shutil.which("java")
        if not java:
            java = next((str(p) for p in Path("/usr/lib/jvm").glob("*/bin/java")), None)
        if not java:
            raise RuntimeError("This Kaggle image needs a Java 17 or newer runtime.")
        javac = os.getenv("NCRUN_JAVAC") or shutil.which("javac") or str(Path(java).resolve().with_name("javac"))
        if not Path(javac).is_file():
            raise RuntimeError("A Java 17+ JDK (including javac) is required to compile NeuralCore. No Python training fallback is used.")
        version = subprocess.check_output([java, "-version"], stderr=subprocess.STDOUT, text=True).strip()
        print("NeuralCore source SHA-256:", source_sha, flush=True)
        print("Java runtime:", version, flush=True)
        print("Compiling", len(java_sources), "NeuralCore Java sources", flush=True)
        subprocess.run([javac, "--release", "17", "-encoding", "UTF-8", "-d", str(classes_dir),
                        *[str(source_root / filename) for filename in java_sources]], check=True)
        raw = scratch / "raw.ncrun"
        command = [java, "-cp", str(classes_dir), "Save.KaggleTrain", str(rows), str(len(labels)),
                   ",".join(map(str, config["hidden"])), str(config["epochs"]),
                   str(config["batch"]), str(config["rate"]), str(raw)]
        if studio:
            command.append(str(properties))
        print("Executing:", command, flush=True)
        start = time.monotonic()
        subprocess.run(command, check=True)
        elapsed = time.monotonic() - start
        run = json.loads(raw.read_text())
        run.update(name=config["name"], features=features, labels=list(labels),
                   examples=[dict(name=f"Row {i+1}", x=x, y=[int(j == c) for j in range(len(labels))])
                             for i, (x, c) in enumerate(examples)])
        with rows.open() as f:
            row_count = sum(1 for _ in f)
        run["execution"] = dict(engine="NeuralCore Java / Save.KaggleTrain", sourceSha256=source_sha,
                                gitCommit=git_commit or None, javaVersion=version, command=command,
                                configuration={k:v for k,v in config.items() if k != "csv"},
                                effectiveWorkers=min(studio["workers"] if studio else 1, config["batch"], row_count),
                                elapsedSeconds=elapsed)
        with output.open("w", encoding="utf8") as f:
            json.dump(run, f, allow_nan=False, separators=(",", ":"))
        print(f"Recorded {len(run['frames'])} checkpoints in {output.name}.")

train(CONFIG, SOURCE, SOURCE_SHA, GIT_COMMIT)
