"""Run the educational portfolio from one entry point.

No patient data or external downloads by default. Install requirements first.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PROJECTS={
    "connectomics":["demo.py","networks.py","spatial.py","visualize.py"],
    "meta-analysis":["meta.py","visualize.py"],
    "diffusion-mri":["pipeline.py","topology.py","visualize.py"],
    "longitudinal-network":["pipeline.py"],
    "network-neuroscience":["models.py","visualize.py"],
    "advanced-diffusion":["crossing.py","visualize.py"],
    "graph-machine-learning":["graph_ml.py","visualize.py"],
    "connectome-prediction":["survival.py","visualize.py"],
    "public-benchmark":["benchmark.py"],
    "scientific-computing":["numerical_lab.py"],
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",choices=PROJECTS,action="append")
    p.add_argument("--tests-only",action="store_true")
    p.add_argument("--public",action="store_true",help="Explicitly allow verified OpenNeuro download")
    args=p.parse_args()
    selected=args.project or list(PROJECTS)
    outcomes=[]
    for project in selected:
        commands=[["-m","unittest","discover","-v"]]
        if not args.tests_only:
            commands.extend([[script] for script in PROJECTS[project]])
            if project=="public-benchmark" and args.public:
                commands.append(["benchmark.py","--public","--output","outputs/public_benchmark.json"])
        for cmd in commands:
            print(f"[{project}] {' '.join(cmd)}",flush=True)
            status=subprocess.run([sys.executable,*cmd],cwd=ROOT/project).returncode
            outcomes.append({"project":project,"command":cmd,"returncode":status})
            if status:
                break
    out=ROOT/"outputs";out.mkdir(exist_ok=True)
    (out/"portfolio_run.json").write_text(json.dumps({"python":sys.version,"steps":outcomes},indent=2)+"\n")
    return int(any(x["returncode"]!=0 for x in outcomes))


if __name__=="__main__":
    raise SystemExit(main())
