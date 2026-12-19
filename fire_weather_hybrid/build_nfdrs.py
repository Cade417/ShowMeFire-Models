"""Build the official pinned fuel model in a private native-library directory."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

COMMIT = "84223b95fd395a62ea344257f80a9949cee71e6e"


def build(source,output):
    from setuptools import Distribution, Extension
    from setuptools.command.build_ext import build_ext
    import pybind11
    source,output = Path(source).resolve(),Path(output).resolve()
    actual = subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()
    if actual != COMMIT:
        raise ValueError(f"NFDRS source must be pinned to {COMMIT}")
    library = source/"lib/NFDRS4"
    files = [Path(__file__).parent/"native/nfdrs_native.cpp",library/"src/deadfuelmoisture.cpp",library/"src/dfmcalcstate.cpp"]
    extension = Extension("_smf_nfdrs",sources=[str(path) for path in files],
        include_dirs=[pybind11.get_include(),str(library/"include")],language="c++",
        extra_compile_args=["/O2","/std:c++17","/EHsc"] if os.name == "nt" else ["-O3","-std=c++17"])
    distribution = Distribution({"name":"smf-nfdrs-binding","ext_modules":[extension]})
    command = build_ext(distribution)
    command.build_lib = str(output)
    command.build_temp = str(output/"build")
    command.ensure_finalized()
    command.run()
    output.mkdir(parents=True,exist_ok=True)
    evidence = {"upstream":"https://github.com/firelab/NFDRS4","commit":COMMIT,
                "source_license":"DeadFuelMoisture source headers: GPL-2.0-or-later",
                "sources":{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
                "python":sys.version.split()[0],"platform":sys.platform}
    (output/"build_manifest.json").write_text(json.dumps(evidence,indent=2)+"\n")
    return output


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(build(args.source,args.output))
