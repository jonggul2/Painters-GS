# The original's train_mcmc.py, train_2d.py and refine.py with our model and render in them.
# Each returns the seconds of its training loop, without the saves.
import functools
import os
import resource
import types

import torch
import torch.multiprocessing as mp
from tqdm import tqdm

from painters.run_io import TrainClock
from bases.AuGS import refine as _refine, train_2d as _train_2d, train_mcmc as _train_mcmc
from bases.AuGS.utils.general_utils import safe_state
from painters.loader import with_globals
from painters.methods.AuGS.model import GaussianModel, Scene, render
from painters.methods.AuGS.projector import GaussianProjector


def _model(pipe):
    return dict(GaussianModel=GaussianModel, Scene=Scene, render=functools.partial(render, pipe=pipe))


# The original makes its progress bar right before the loop, so the clock starts there.
def _training(fn, dataset, opt, pipe, names, on_save=None, **kw):
    clock = TrainClock()

    class TimedScene(Scene):
        def save(self, iteration):
            if on_save is not None:
                on_save(iteration, clock, self)
            if iteration == opt.iterations:
                with clock.exclude():
                    super().save(iteration)

    def progress_bar(*args, **kwargs):
        bar = tqdm(*args, **kwargs)
        clock.start()
        return bar

    with_globals(fn, **{**_model(pipe), "Scene": TimedScene, "tqdm": progress_bar, **names})(
        dataset, opt, pipe, **kw)
    return clock.elapsed()


def train_mcmc(args, dataset, opt, pipe, **kw):
    return _training(_train_mcmc.training, dataset, opt, pipe, {"args": args}, **kw)


def refine(dataset, opt, pipe, **kw):
    return _training(_refine.training, dataset, opt, pipe, {}, **kw)


def _train_2d_kernels(*args):
    clock = TrainClock()
    loop_sec = []

    def progress_bar(images):
        clock.start()
        yield from tqdm(images)
        loop_sec.append(clock.elapsed())

    with_globals(_train_2d.train_2d_kernels, tqdm=progress_bar)(*args)
    return loop_sec[0]


# torch 2.6 changed the default of torch.load
_torch = types.SimpleNamespace(**{**vars(torch), "load": functools.partial(torch.load, weights_only=False)})


# stage 2 starts a worker per batch of kernels: more open files than the default limit of 1024
def _raise_fd_limit(want=65536):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < min(want, hard):
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(want, hard), hard))


def train_2d(args, dataset):
    _raise_fd_limit()
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    safe_state(silent=args.quiet, seed=args.seed)

    render_results, gaussian_count = with_globals(
        _train_2d.get_rendering_result, **_model(dataset))(dataset, args.iterations)
    depth_maps = render_results["depth"]
    torch.cuda.empty_cache()

    loop_sec = _train_2d_kernels(args, gaussian_count * args.ratio,
                                 render_results["render"], render_results["gt"],
                                 render_results["depth"])
    del render_results
    torch.cuda.empty_cache()

    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    torch.set_num_threads(1)

    with_globals(_train_2d.project_2d_kernels, torch=_torch, GaussianProjector=GaussianProjector,
                 **_model(dataset))(args, dataset, depth_maps)
    return loop_sec
