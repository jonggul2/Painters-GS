import contextlib
import json
import logging
import os
import random
import time

import numpy as np
import torch


class TrainClock:
    def __init__(self):
        self._t0 = None
        self._excluded = 0.0

    def start(self):
        torch.cuda.synchronize()
        self._excluded = 0.0
        self._t0 = time.time()

    @contextlib.contextmanager
    def exclude(self):
        torch.cuda.synchronize()
        _s = time.time()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            self._excluded += time.time() - _s

    def elapsed(self):
        torch.cuda.synchronize()
        return max(0.0, (time.time() - self._t0) - self._excluded)


# outside the training time, and the random state stays as it was; the last iteration is saved after the loop
def save_and_test(args, iteration, clock, scene, save, render, tb_writer=None):
    saves = iteration in args.save_iterations and iteration != args.iterations
    if not saves and iteration not in args.test_iterations:
        return
    state = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()
    with clock.exclude(), torch.no_grad():
        if saves:
            save(iteration)
        if iteration in args.test_iterations:
            train = scene.getTrainCameras()
            for name, views in (("test", scene.getTestCameras()),
                                ("train", [train[i % len(train)] for i in range(5, 30, 5)])):
                if not views:
                    continue
                l1 = psnr = 0.0
                for view in views:
                    image, gt = render(view).clamp(0.0, 1.0), view.original_image.cuda().clamp(0.0, 1.0)
                    l1 += (image - gt).abs().mean().double()
                    psnr += -10.0 * ((image - gt) ** 2).flatten(1).mean(1).log10().mean().double()
                l1, psnr = l1 / len(views), psnr / len(views)
                logging.info(f"[ITER {iteration}] Evaluating {name}: L1 {l1} PSNR {psnr}")
                if tb_writer is not None:
                    tb_writer.add_scalar(name + "/loss_viewpoint - l1_loss", l1, iteration)
                    tb_writer.add_scalar(name + "/loss_viewpoint - psnr", psnr, iteration)
        torch.cuda.empty_cache()
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state_all(state[3])


def get_logger(path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(os.path.join(path, "outputs.log"))
    fh.setLevel(logging.INFO)
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# a killed run leaves the old file, not half of a new one
def write_json(path, data, indent):
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp, "w") as fp:
            json.dump(data, fp, indent=indent)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# a broken file stops the run instead of being overwritten
def read_json(path):
    if not os.path.exists(path):
        return {}
    with open(path) as fp:
        try:
            return json.load(fp)
        except ValueError as e:
            raise SystemExit(f"{path} is not valid JSON ({e}); refusing to overwrite it")


def make_tb_writer(model_path):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return None
    return SummaryWriter(model_path)


def save_layer1(model_path, iteration, layer1):
    layer_dir = os.path.join(model_path, "point_cloud", f"iteration_{iteration}", "layer_1")
    os.makedirs(layer_dir, exist_ok=True)
    layer1.save_ply(os.path.join(layer_dir, "point_cloud.ply"))
    layer1.save_mlp_checkpoints(layer_dir)
    layer1.save_optimizer_state(layer_dir)


def write_time_record(model_path, mode, iters_total, total_sec, l0_sec,
                      joint_sec):
    rec = {"mode": mode, "iters": iters_total, "total_sec": total_sec,
           "base_sec": l0_sec, "residual_sec": joint_sec}
    write_json(os.path.join(model_path, "training_time.json"), rec, indent=2)
