"""Build the portable notebook toolkit from the checked-out Java sources."""
import os
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
jdk = Path(os.environ["JAVA_HOME"]) / "bin" if "JAVA_HOME" in os.environ else Path("")
exe = ".exe" if os.name == "nt" else ""
with tempfile.TemporaryDirectory() as temp:
    temp = Path(temp)
    classes = temp / "classes"
    classes.mkdir()
    sources = [str(p) for folder in ("NeuralNetwork","Save") for p in (root/"src"/folder).rglob("*.java")]
    subprocess.run([str(jdk/("javac"+exe)), "--release","17","-encoding","UTF-8","-d",str(classes),*sources],check=True)
    jar = temp / "neuralcore.jar"
    subprocess.run([str(jdk/("jar"+exe)), "--create","--file",str(jar),"-C",str(classes),"."],check=True)
    with ZipFile(root/"public/downloads/neuralcore-kit.zip","w",ZIP_DEFLATED) as z:
        z.write(jar,"neuralcore.jar")
        for name in ("README.md","ncrun.py"):
            z.write(root/"integrations"/name,name)

