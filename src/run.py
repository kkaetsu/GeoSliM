"""Run one paper experiment or the complete offline smoke test."""
import argparse
import csv
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FLOWS = {"lrwg": ("independent", "sinkhorn", "geoslim"),
         "sidechain": ("sinkhorn", "geoslim"), "agnews": ("sinkhorn", "geoslim")}


def write_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def smoke(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.data_dir is None:
        from smoke_inputs import create_fixtures
        data_dir = out/"fixtures"
        create_fixtures(data_dir)
    else:
        data_dir = args.data_dir.resolve()
    commands = [("torsions", ["torsions", "--data-dir", str(data_dir)]),
                ("timing", ["timing", "--device", args.device])]
    for task, methods in FLOWS.items():
        inputs = [] if task == "lrwg" else ["--data-dir", str(data_dir)]
        for method in methods:
            commands.append((f"{task}-{method}", ["flow", "--task", task, "--method", method,
                                                  "--device", args.device, *inputs]))
    for name, options in commands:
        subprocess.run([sys.executable,str(HERE/"run.py"),*options,"--profile","smoke","--output",str(out/name)],
                       check=True)
    for dist in ("random","shifted","clustered"):
        subprocess.run([sys.executable,str(HERE/"benchmark_circle_ot_solvers.py"),"--device","cpu",
                        "--sizes","16,272","--directions","2","--seeds","0","--repeat","1","--warmup","1",
                        "--solvers","coarse_refine,cyclic_chunked","--reference-solver","cyclic_chunked",
                        "--distribution",dist,"--output-dir",str(out/f"circle-{dist}")],check=True)
    versions = {name: metadata.version(name) for name in
                ("jax","jaxlib","flax","optax","diffrax","ott-jax","POT","numpy","scipy")}
    report = {"input": "synthetic fixtures" if args.data_dir is None else "user-supplied caches",
              "versions": versions, "commands": [name for name,_ in commands],
              "flows": [json.loads((out/name/"results.json").read_text()) for name,opts in commands if opts[0] == "flow"]}
    for row in report["flows"]:
        if row["updates"] != 2 or row["backend"] != args.device:
            raise RuntimeError(f"Incorrect step count or backend: {row}")
    (out/"verification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"Completed the smoke test. See {out/'verification.json'}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment",choices=("smoke","torsions","timing","flow","evaluate"))
    parser.add_argument("--profile",choices=("smoke","paper"),help="Defaults to paper except for the smoke suite")
    parser.add_argument("--device",choices=("gpu","cpu"),help="Defaults to gpu except for CPU-only torsions")
    parser.add_argument("--output",type=Path,required=True,help="New directory for this run")
    parser.add_argument("--data-dir",type=Path,help="Prepared caches for smoke, torsions, or real-data flows")
    parser.add_argument("--seed",type=int,help="Run one seed in torsions, timing, flow, or evaluate")
    parser.add_argument("--task",choices=tuple(FLOWS),help="Dataset for flow or evaluate (default: lrwg)")
    parser.add_argument("--method",choices=("geoslim","sinkhorn","independent"),
                        help="Coupling method for flow or evaluate (default: geoslim)")
    parser.add_argument("--size",type=int,help="Endpoint batch size for torsions or timing")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a specific checkpoint for one seed")
    parser.add_argument("--endpoints-dir", type=Path, help="Use archived timing endpoint blocks")
    args = parser.parse_args()
    if args.size is not None and args.experiment not in ("torsions", "timing"):
        parser.error("--size is supported only by torsions and timing")
    if args.experiment in ("flow", "evaluate"):
        args.task = args.task or "lrwg"
        args.method = args.method or "geoslim"
        if args.method not in FLOWS[args.task]:
            parser.error(f"The {args.task} comparisons use {', '.join(FLOWS[args.task])}")
    elif args.task is not None or args.method is not None:
        parser.error("--task and --method are supported only by flow and evaluate")
    if args.data_dir is not None and (args.experiment == "timing" or args.task == "lrwg"):
        parser.error("--data-dir is for real-data inputs. The timing command uses --endpoints-dir and lrwg generates its own inputs.")
    if args.experiment == "smoke" and (args.seed is not None or args.profile == "paper"):
        parser.error("The smoke suite uses fixed seeds and the smoke profile")
    if args.experiment == "torsions" and args.device == "gpu":
        parser.error("torsions runs on the CPU")
    args.profile = args.profile or ("smoke" if args.experiment == "smoke" else "paper")
    args.device = args.device or ("cpu" if args.experiment == "torsions" else "gpu")
    if args.size is not None:
        if args.experiment == "torsions" and args.size < 2:
            parser.error("torsions requires at least two endpoints per batch")
        if args.experiment == "timing" and (
                (args.profile == "paper" and args.size not in (8192, 16384))
                or (args.profile == "smoke" and not 2 <= args.size <= 26)):
            parser.error("Timing sizes are 8192 or 16384 for paper, and 2–26 for smoke")
    if args.endpoints_dir and (args.experiment != "timing" or args.profile != "paper"):
        parser.error("--endpoints-dir requires a paper timing run")
    if args.checkpoint and (args.experiment != "evaluate" or args.seed is None):
        parser.error("--checkpoint requires evaluate and an explicit --seed")
    if args.experiment == "evaluate" and args.profile == "smoke" and not args.checkpoint:
        parser.error("The smoke architecture requires an explicit smoke checkpoint")
    if args.output.exists():
        parser.error(f"The output directory already exists: {args.output}")
    if args.experiment == "smoke":
        smoke(args)
        return
    data_dir = (args.data_dir or Path("data")).resolve()
    if args.experiment == "torsions":
        from torsions import run_torsions
        sizes = [args.size] if args.size else ([16] if args.profile=="smoke" else [256,512])
        seeds = [args.seed] if args.seed is not None else ([0] if args.profile=="smoke" else range(5))
        rows = [row for n in sizes for seed in seeds for row in
                run_torsions(data_dir,n,4 if args.profile=="smoke" else 128,seed)]
        args.output.mkdir(parents=True)
        write_rows(args.output/"results.csv",rows)
        return
    os.environ["JAX_PLATFORMS"] = "cuda,cpu" if args.device=="gpu" else "cpu"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE","false")
    for package in ("PYTORCH","JAX","CUPY","TENSORFLOW"):
        os.environ["POT_BACKEND_DISABLE_"+package] = "1"
    if args.experiment == "timing":
        os.environ["JAX_THREEFRY_PARTITIONABLE"] = "true"
        os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "float32"
    import jax
    if jax.default_backend() != args.device:
        raise RuntimeError(f"Requested {args.device}, found {jax.devices()}")
    print(f"{args.experiment} on {jax.devices()[0].device_kind}",flush=True)
    if args.experiment == "timing":
        from timing import run_timing
        n = args.size or (16 if args.profile=="smoke" else 8192)
        seeds = [args.seed] if args.seed is not None else ([7300] if args.profile=="smoke" else range(7300,7306))
        args.output.mkdir(parents=True)
        rows = [row for seed in seeds for manifold in ("sphere","torus")
                for row in run_timing(manifold,n,seed,args.profile,args.output,args.endpoints_dir)]
        write_rows(args.output/"results.csv",rows)
        return
    from flows import run_flow
    seeds = [args.seed] if args.seed is not None else ([42] if args.profile=="smoke" else range(42,47))
    if len(seeds) > 1:
        args.output.mkdir(parents=True)
    for seed in seeds:
        checkpoint = None
        if args.experiment == "evaluate":
            checkpoint = args.checkpoint or HERE.parent / "checkpoints" / args.task / args.method / f"seed-{seed}.msgpack"
            if not checkpoint.is_file():
                parser.error(f"Missing checkpoint: {checkpoint}")
        out = args.output if len(seeds) == 1 else args.output / f"seed-{seed}"
        run_flow(args.task, args.method, seed, args.profile, data_dir, out, checkpoint=checkpoint)


if __name__ == "__main__":
    main()
