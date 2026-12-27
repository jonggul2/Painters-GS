from pathlib import Path
import os
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from tqdm import tqdm
from argparse import ArgumentParser

from bases.GaussianSplatting.utils.loss_utils import ssim
from lpipsPyTorch import LPIPS
from bases.GaussianSplatting.utils.image_utils import psnr
from painters.cfg_args import load_cfg_args
from painters.registry import add_model_path, base_names
from painters.run_io import read_json, write_json


def readImages(renders_dir, gt_dir):
    renders = []
    gts = []
    image_names = []
    for fname in sorted(os.listdir(renders_dir)):
        render = Image.open(renders_dir / fname)
        gt = Image.open(gt_dir / fname)
        renders.append(tf.to_tensor(render).unsqueeze(0)[:, :3, :, :].cuda())
        gts.append(tf.to_tensor(gt).unsqueeze(0)[:, :3, :, :].cuda())
        image_names.append(fname)
    return renders, gts, image_names

# without the training state (.pth), with the two folders IBGS renders from
def storage_mb(scene_dir, iteration):
    files = [f for f in Path(scene_dir, "point_cloud", f"iteration_{iteration}").rglob("*") if f.suffix != ".pth"]
    files += Path(scene_dir, "color_aggregate_checkpoint", iteration).rglob("*")
    files += Path(scene_dir, "test_time_data", f"ours_{iteration}").rglob("*")
    return sum(f.stat().st_size for f in files if f.is_file()) / (1024 * 1024)

def format_time(sec):
    return f"{int(sec // 60)}m{int(sec % 60)}s"

def summary_row(scene_dir, method, scores, fps):
    cfg = load_cfg_args(scene_dir)
    row = {"model": os.path.basename(os.path.dirname(scene_dir)), "base": cfg.base,
           "dataset": os.path.basename(cfg.source_path.rstrip("/")), "folder": os.path.basename(os.path.abspath(scene_dir)),
           "psnr": round(scores["PSNR"], 4), "ssim": round(scores["SSIM"], 6), "lpips": round(scores["LPIPS"], 6),
           "storage_mb": round(storage_mb(scene_dir, method.split("_")[-1]), 2)}
    if fps is not None:
        row["fps"] = round(fps, 2)
    time = read_json(os.path.join(scene_dir, "training_time.json"))
    if time:
        row.update(iters=time["iters"], train_time=format_time(time["total_sec"]), train_time_sec=time["total_sec"])
        if time["base_sec"] > 0:
            row.update(base_time=format_time(time["base_sec"]), residual_time=format_time(time["residual_sec"]))
    return row

def write_summary(path, rows):
    new = {row["folder"] for row in rows}
    rows = [row for row in read_json(path).get("per_scene", []) if row["folder"] not in new] + rows
    rows.sort(key=lambda row: (row["dataset"], row["folder"]))
    average = {}
    for key, digits in (("psnr", 4), ("ssim", 6), ("lpips", 6), ("storage_mb", 2), ("fps", 2), ("train_time_sec", None)):
        values = [row[key] for row in rows if key in row]
        if values:
            mean = sum(values) / len(values)
            average.update({"train_time": format_time(mean)} if key == "train_time_sec" else {key: round(mean, digits)})
    write_json(path, {"per_scene": rows, "average": average}, indent=2)
    print("Average of the {} scenes in {}:".format(len(rows), path))
    for key, value in average.items():
        print("  {:<10}: {}".format(key, value))

def evaluate(model_paths):

    full_dict = {}
    per_view_dict = {}
    summary = []
    print("")

    for scene_dir in model_paths:
        if not any(Path(scene_dir, "test").glob("*/renders/*")):
            raise SystemExit(f"[metrics] {scene_dir} has no test views to measure: it was trained without --eval."
                             if not load_cfg_args(scene_dir).eval else
                             f"[metrics] no images in {scene_dir}/test/*/renders -- run render.py -m {scene_dir} first")

    lpips = LPIPS(net_type='vgg').cuda()
    for scene_dir in model_paths:
        print("Scene:", scene_dir)
        full_dict[scene_dir] = {}
        per_view_dict[scene_dir] = {}

        test_dir = Path(scene_dir) / "test"
        fps = read_json(scene_dir + "/results.json").get("FPS", {})
        last = "ours_{}".format(load_cfg_args(scene_dir).iterations)

        for method in os.listdir(test_dir):
            print("Method:", method)

            full_dict[scene_dir][method] = {}
            per_view_dict[scene_dir][method] = {}

            method_dir = test_dir / method
            gt_dir = method_dir/ "gt"
            renders_dir = method_dir / "renders"
            renders, gts, image_names = readImages(renders_dir, gt_dir)

            ssims = []
            psnrs = []
            lpipss = []

            for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
                ssims.append(ssim(renders[idx], gts[idx]))
                psnrs.append(psnr(renders[idx], gts[idx]))
                lpipss.append(lpips(renders[idx], gts[idx]))

            print("  SSIM : {:>12.7f}".format(torch.tensor(ssims).mean(), ".5"))
            print("  PSNR : {:>12.7f}".format(torch.tensor(psnrs).mean(), ".5"))
            print("  LPIPS: {:>12.7f}".format(torch.tensor(lpipss).mean(), ".5"))
            print("")

            full_dict[scene_dir][method].update({"SSIM": torch.tensor(ssims).mean().item(),
                                                    "PSNR": torch.tensor(psnrs).mean().item(),
                                                    "LPIPS": torch.tensor(lpipss).mean().item()})
            per_view_dict[scene_dir][method].update({"SSIM": {name: ssim for ssim, name in zip(torch.tensor(ssims).tolist(), image_names)},
                                                        "PSNR": {name: psnr for psnr, name in zip(torch.tensor(psnrs).tolist(), image_names)},
                                                        "LPIPS": {name: lp for lp, name in zip(torch.tensor(lpipss).tolist(), image_names)}})

            if method == last or not (test_dir / last).is_dir():   # one row per run, of its last iteration
                summary.append(summary_row(scene_dir, method, full_dict[scene_dir][method], fps.get("test_fps")))
                if fps:
                    full_dict[scene_dir][method]["FPS"] = round(fps["test_fps"], 2)

        if fps:
            full_dict[scene_dir]["FPS"] = fps
        write_json(scene_dir + "/results.json", full_dict[scene_dir], indent=True)
        write_json(scene_dir + "/per_view.json", per_view_dict[scene_dir], indent=True)

    write_summary(os.path.join(os.path.dirname(model_paths[0]), "metrics_summary.json"), summary)

def main():
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters", allow_abbrev=False)
    add_model_path(parser, nargs="+")
    parser.add_argument("--base", choices=base_names())  # as render.py; the metrics are the same for all
    parser.add_argument("--gpu", default="-1")
    args = parser.parse_args()
    evaluate([os.path.normpath(path) for path in args.model_paths])
