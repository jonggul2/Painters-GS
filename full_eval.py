#!/usr/bin/env python
import argparse
import os
import subprocess
import sys

mipnerf360_outdoor_scenes = ["bicycle", "garden", "stump", "flowers", "treehill"]
mipnerf360_indoor_scenes = ["room", "counter", "kitchen", "bonsai"]
tanks_and_temples_scenes = ["truck", "train"]
deep_blending_scenes = ["drjohnson", "playroom"]

paper_scenes = ["bicycle", "garden", "stump",
                "room", "counter", "kitchen", "bonsai",
                "drjohnson", "playroom", "truck", "train"]

DATASETS = {
    "mipnerf360_outdoor": dict(
        dir="mipnerf360", scenes=mipnerf360_outdoor_scenes,
        resolution=4, voxel_size=0.001, l1_init_k=1, l0_lr_scale=0.1),
    "mipnerf360_indoor": dict(
        dir="mipnerf360", scenes=mipnerf360_indoor_scenes,
        resolution=2, voxel_size=0.001, l1_init_k=4, l0_lr_scale=0.2),
    "tandt": dict(
        dir="tandt", scenes=tanks_and_temples_scenes,
        resolution=-1, voxel_size=0.01, l1_init_k=4, l0_lr_scale=0.2),
    "deep_blending": dict(
        dir="db", scenes=deep_blending_scenes,
        resolution=-1, voxel_size=0.005, l1_init_k=4, l0_lr_scale=0.2),
}

BASE_SETTINGS = {
    "AuGS": {
        "l0_lr_scale": {"mipnerf360_outdoor": 0.4, "mipnerf360_indoor": 0.7,
                        "tandt": 0.7, "deep_blending": 0.7},
    },
    "StudentSplattingScooping": {
        "iterations": {"garden": 40000, "room": 40000, "counter": 40000,
                       "kitchen": 40000, "bonsai": 40000, "truck": 40000,
                       "train": 40000, "stump": 20000},
        "joint_start_iter": {"garden": 20000, "room": 20000, "counter": 20000,
                             "kitchen": 20000, "bonsai": 20000, "truck": 20000,
                             "train": 20000, "stump": 15000},
        "l1_update_until": {"garden": 15000, "room": 15000, "counter": 15000,
                            "kitchen": 15000, "bonsai": 15000, "truck": 15000,
                            "train": 15000, "stump": 5000},
    },
}

RECIPE = ("resolution", "voxel_size", "l1_init_k", "l0_lr_scale",
          "joint_start_iter", "l1_update_until")

MODES = ("painters", "vanilla")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from painters.registry import base_names  # noqa: E402


def dataset_of(scene):
    for name, row in DATASETS.items():
        if scene in row["scenes"]:
            return name, row
    return None, None


def settings_for(base, scene):
    name, row = dataset_of(scene)
    if row is None:
        raise SystemExit("[full_eval] %r is not a benchmark scene -- see the "
                         "scene lists in full_eval.py, or call train.py with -s"
                         % scene)
    out = {k: row[k] for k in RECIPE if k in row}
    for flag, table in BASE_SETTINGS.get(base, {}).items():
        v = table.get(scene, table.get(name))
        if v is not None:
            out[flag] = v
    return name, out


def train_flags(base, scene):
    flags = []
    for flag, v in settings_for(base, scene)[1].items():
        if flag == "resolution":
            flags += ["-r", v] if v != -1 else []
        else:
            flags += ["--" + flag, v]
    return flags


def warn_resized(resolutions, argv):
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("-i", "--images", default="images")
    pre.add_argument("-r", "--resolution")
    known = pre.parse_known_args(argv)[0]
    resolutions = sorted(set(resolutions) - {-1})
    if resolutions and known.images != "images" and known.resolution is None:
        print("[warning] the images in %s are resized again, by the benchmark's -r %s; -r 1 uses them as they are"
              % (known.images, " or ".join(map(str, resolutions))), flush=True)


def main():
    p = argparse.ArgumentParser(description="Reproduce the Painters-GS paper numbers.",
                                allow_abbrev=False,
                                epilog="bases: %s" % " ".join(base_names()))
    p.add_argument("--base", default="ResGS")
    p.add_argument("--mode", default="painters")
    p.add_argument("--scenes", nargs="+", metavar="SCENE")
    p.add_argument("--data", metavar="DIR")
    p.add_argument("-m360", "--mipnerf360", metavar="DIR")
    p.add_argument("-tat", "--tanksandtemples", metavar="DIR")
    p.add_argument("-db", "--deepblending", metavar="DIR")
    p.add_argument("--output_path", metavar="DIR")
    p.add_argument("--gpu", default="-1")
    p.add_argument("--skip_training", action="store_true")
    p.add_argument("--skip_rendering", action="store_true")
    p.add_argument("--skip_metrics", action="store_true")
    p.add_argument("-n", "--dry_run", action="store_true")
    args, train_extra = p.parse_known_args()

    # a given path is relative to the caller's folder, a default to this repository
    for name, default in (("data", "./data"), ("output_path", "./output"), ("mipnerf360", None),
                          ("tanksandtemples", None), ("deepblending", None)):
        given = getattr(args, name)
        setattr(args, name, os.path.abspath(given) if given else default)

    roots = {"mipnerf360": args.mipnerf360, "tandt": args.tanksandtemples,
             "db": args.deepblending}

    def source(scene):
        row = dataset_of(scene)[1]
        return os.path.join(roots[row["dir"]] or os.path.join(args.data, row["dir"]),
                            scene)

    known = base_names()
    bases = known if args.base == "all" else args.base.split()
    modes = list(MODES) if args.mode == "all" else args.mode.split()
    scenes = args.scenes or list(paper_scenes)
    for b in bases:
        if b not in known:
            raise SystemExit("[full_eval] unknown base %r -- bases: %s"
                             % (b, " ".join(known)))
    for m in modes:
        if m not in MODES:
            raise SystemExit("[full_eval] unknown mode %r -- this driver runs %s"
                             % (m, " | ".join(MODES)))
    for s in scenes:
        settings_for(bases[0], s)

    os.chdir(ROOT)

    if train_extra and args.skip_training:
        raise SystemExit("[full_eval] %s only reach train.py, and --skip_training "
                         "skips it." % " ".join(train_extra))

    if not args.dry_run and not (args.skip_training and args.skip_rendering):
        missing = [x for x in scenes if not os.path.isdir(source(x))]
        if missing:
            raise SystemExit(
                "[full_eval] no data for: %s\n  expected %s\n"
                "See the Datasets section of README.md, or point --data / -m360 / "
                "-tat / -db at where it is."
                % (" ".join(missing), source(missing[0])))

    if not args.skip_training:
        warn_resized([settings_for(bases[0], s)[1]["resolution"] for s in scenes], train_extra)

    py = sys.executable
    gpu_note = ""
    if args.gpu != "-1":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        gpu_note = "CUDA_VISIBLE_DEVICES=%s " % args.gpu

    def run(*cmd):
        cmd = [str(c) for c in cmd]
        print(gpu_note + " ".join(cmd), flush=True)
        if not args.dry_run:
            try:
                subprocess.check_call(cmd)
            except subprocess.CalledProcessError as e:
                raise SystemExit("[full_eval] failed (exit %d)" % e.returncode)

    for base in bases:
        for mode in modes:
            token = "Painters" if mode == "painters" else mode
            outroot = os.path.join(args.output_path, "%s_%s" % (base, token))
            outs = [os.path.join(outroot, s) for s in scenes]

            if not args.skip_training:
                for scene, out in zip(scenes, outs):
                    run(py, "-u", "train.py", "--base", base, "--mode", mode,
                        "-s", source(scene), "-m", out, "--eval", *train_extra)
            if not args.skip_rendering:
                for scene, out in zip(scenes, outs):
                    run(py, "-u", "render.py", "-m", out, "-s", source(scene))
            if not args.skip_metrics:
                run(py, "-u", "metrics.py", "-m", *outs)
                print("Done. %s/metrics_summary.json" % outroot, flush=True)


if __name__ == "__main__":
    main()
