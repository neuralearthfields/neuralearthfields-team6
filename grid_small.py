"""Task 04 helpers for starter_grid_small.ipynb (tasks/04-grid-shrink-lowest-s.md).

SphericalHarmonics, MultiResGrid and GridSHMLP are copied unchanged from run4_grid_zero_error.ipynb.
GPUBatches, LandCoverTask and HardExampleReplay come from there too, but take their settings as
arguments instead of reading the notebook's global `cfg`. New here: a wall-clock learning-rate
schedule and deadline stop (§3.2), best-E snapshots (§2.2), Weights & Biases logging that never
stops a run (§2.4), the fp16 grid-table export (§4) and ONNX E on all points (§2.3).
"""

import copy
import math
import time
import warnings
from datetime import datetime

import lightning as L
import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper
from torch import nn
from torch.utils.data import IterableDataset
from torchmetrics.classification import MulticlassAccuracy


# --------------------------------------------------------------------------------------------
# Model (unchanged from run 4)
# --------------------------------------------------------------------------------------------
class SphericalHarmonics(nn.Module):
    """Real orthonormal spherical harmonics Y_lm (l < L) of [lon, lat] degrees -> L*L features.

    Fully normalized associated Legendre recurrence: every value stays O(1), so float32 is safe.
    """

    def __init__(self, L):
        super().__init__()
        self.L = L
        m = torch.arange(L, dtype=torch.float64)
        diag = torch.ones(L, dtype=torch.float64)
        diag[1:] = torch.sqrt((2 * m[1:] + 1) / (2 * m[1:]))
        self.register_buffer(
            "diag", (torch.cumprod(diag, 0) / math.sqrt(4 * math.pi)).float()
        )
        self.register_buffer("m", m.float())
        a = torch.zeros(L, L, dtype=torch.float64)
        b = torch.zeros(L, L, dtype=torch.float64)
        for l in range(2, L):
            for mm in range(l - 1):
                a[l, mm] = math.sqrt((4 * l * l - 1) / (l * l - mm * mm))
                b[l, mm] = math.sqrt(((l - 1) ** 2 - mm * mm) / (4 * (l - 1) ** 2 - 1))
        self.register_buffer("a", a.float())
        self.register_buffer("b", b.float())

    def extra_repr(self):  # makes L part of repr(model) -> checkpoint hash
        return f"L={self.L}"

    def forward(self, coords):
        rad = coords * (torch.pi / 180)
        lon, lat = rad[:, :1], rad[:, 1:]
        x, s = lat.sin(), lat.cos()  # cos(colatitude), sin(colatitude)
        mphi = lon * self.m  # [B, L]
        cos_m, sin_m = mphi.cos(), mphi.sin()
        pmm = self.diag * s**self.m  # normalized P_mm for every m, [B, L]
        prev2, prev1 = None, pmm[:, :1]
        feats = [pmm[:, :1]]  # Y_00
        for l in range(1, self.L):
            parts = []
            if l >= 2:  # m = 0..l-2: three-term recurrence in l
                parts.append(
                    self.a[l, : l - 1]
                    * (x * prev1[:, : l - 1] - self.b[l, : l - 1] * prev2[:, : l - 1])
                )
            parts.append(math.sqrt(2 * l + 1) * x * pmm[:, l - 1 : l])  # m = l-1
            parts.append(pmm[:, l : l + 1])  # m = l
            cur = torch.cat(parts, 1)  # P_lm, m = 0..l
            feats += [
                cur[:, :1],
                math.sqrt(2) * cur[:, 1:] * cos_m[:, 1 : l + 1],
                math.sqrt(2) * cur[:, 1:] * sin_m[:, 1 : l + 1],
            ]
            prev2, prev1 = prev1, cur
        return torch.cat(feats, 1)  # [B, L*L]


class MultiResGrid(nn.Module):
    """Multi-resolution lon/lat feature grid with bilinear interpolation (Instant-NGP idea, 2D on the sphere).

    Level i is an equirectangular node grid with spacing deg_i (geometric from coarsest_deg to finest_deg),
    wrapping in longitude (no seam at +-180) and with node rows on both poles. Levels with at most
    2**log2_table nodes are stored densely; finer levels are hashed into 2**log2_table rows.
    All levels share one table, so a level lookup is a single Gather in ONNX.
    """

    PRIME = 2654435761  # y * PRIME stays < 2**63 for any y here, so int64 never overflows

    def __init__(self, levels=12, features=2, coarsest_deg=2.0, finest_deg=0.03, log2_table=22):
        super().__init__()
        self.levels, self.features = levels, features
        self.coarsest_deg, self.finest_deg, self.log2_table = coarsest_deg, finest_deg, log2_table
        self.table_size = 2**log2_table
        growth = (coarsest_deg / finest_deg) ** (1 / (levels - 1))
        self.specs, offset = [], 0  # (W, H, hashed, offset) per level
        for i in range(levels):
            deg = coarsest_deg / growth**i
            W = math.ceil(360 / deg)  # nodes per row (wraps: node W == node 0)
            H = math.ceil(180 / deg) + 1  # node rows, first at -90, last at +90
            hashed = W * H > self.table_size
            self.specs.append((W, H, hashed, offset))
            offset += self.table_size if hashed else W * H
        self.table = nn.Parameter(torch.empty(offset, features).uniform_(-1e-4, 1e-4))

    def extra_repr(self):  # part of repr(model) -> checkpoint hash
        return (
            f"levels={self.levels}, features={self.features}, coarsest_deg={self.coarsest_deg}, "
            f"finest_deg={self.finest_deg}, log2_table={self.log2_table}"
        )

    def level_indices(self, coords):
        """Per level: table rows of the 4 corners and the bilinear weights fx, fy."""
        lon, lat = coords[:, 0], coords[:, 1]
        for W, H, hashed, offset in self.specs:
            u = (lon + 180) * W / 360  # multiply first: exact at nodes and at lon = 180
            v = (lat + 90) * (H - 1) / 180
            x0f = torch.floor(u)
            y0f = torch.floor(v).clamp(0, H - 2)  # lat = +90 lands in the top cell with fy = 1
            fx, fy = (u - x0f)[:, None], (v - y0f)[:, None]
            x0 = torch.remainder(x0f.long(), W)
            x1 = torch.remainder(x0 + 1, W)
            y0 = y0f.long()
            y1 = y0 + 1

            def corner(x, y):
                idx = torch.remainder(x + y * self.PRIME, self.table_size) if hashed else y * W + x
                return idx + offset

            yield (corner(x0, y0), corner(x1, y0), corner(x0, y1), corner(x1, y1)), fx, fy

    def forward(self, coords):
        out = []
        for (i00, i10, i01, i11), fx, fy in self.level_indices(coords):
            t = self.table
            out.append(
                t[i00] * (1 - fx) * (1 - fy) + t[i10] * fx * (1 - fy)
                + t[i01] * (1 - fx) * fy + t[i11] * fx * fy
            )
        return torch.cat(out, 1)  # [B, levels * features]


class GridSHMLP(nn.Module):
    """[MultiResGrid(lon, lat), SH_L(lon, lat)] -> ReLU MLP -> class logits."""

    def __init__(self, num_classes, sh_L=16, hidden=256, layers=2, **grid_kwargs):
        super().__init__()
        self.grid = MultiResGrid(**grid_kwargs)
        self.sh = SphericalHarmonics(sh_L)
        dims = [self.grid.levels * self.grid.features + sh_L * sh_L] + [hidden] * layers
        blocks = []
        for i in range(layers):
            blocks += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        self.mlp = nn.Sequential(*blocks, nn.Linear(hidden, num_classes))

    def forward(self, coords):
        return self.mlp(torch.cat([self.grid(coords), self.sh(coords)], 1))


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
class GPUBatches(IterableDataset):
    """Endless shuffled batches sliced from tensors kept on the device (one permutation per epoch).

    When `hard` (indices of misclassified training points) is non-empty, a `hard_fraction` share of
    every batch is drawn from it, uniformly with replacement.
    """

    def __init__(self, data, batch_size, seed, device, hard_fraction=0.0):
        self.device = device
        self.coords, self.targets = data.coords.to(device), data.targets.to(device)
        self.batch_size, self.hard_fraction = batch_size, hard_fraction
        self.hard = torch.empty(0, dtype=torch.long, device=device)
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def __iter__(self):
        n, B, device = len(self.targets), self.batch_size, self.device
        while True:
            order = torch.randperm(n, device=device, generator=self.generator)
            for start in range(0, n - B + 1, B):
                index = order[start : start + B]
                if len(self.hard):
                    k = int(B * self.hard_fraction)
                    pick = torch.randint(
                        0, len(self.hard), (k,), device=device, generator=self.generator
                    )
                    index = torch.cat((index[: B - k], self.hard[pick]))
                yield self.coords[index], self.targets[index]


# --------------------------------------------------------------------------------------------
# Weights & Biases: a failure warns and turns logging off, it never stops a run (§2.4)
# --------------------------------------------------------------------------------------------
class WandbLog:
    def __init__(self, **init_kwargs):
        self.run = None
        try:
            import wandb

            self.wandb = wandb
            self.run = wandb.init(**init_kwargs)
            print(f"W&B run: {self.run.url or self.run.name} (mode {self.run.settings.mode})")
        except Exception as error:  # noqa: BLE001 - logging must never stop training
            warnings.warn(f"W&B disabled: {error!r}")
            self.run = None

    def _safe(self, fn, *args, **kwargs):
        if self.run is None:
            return
        try:
            fn(*args, **kwargs)
        except Exception as error:  # noqa: BLE001
            warnings.warn(f"W&B call failed, logging turned off: {error!r}")
            self.run = None

    def log(self, values, step=None):
        self._safe(lambda: self.run.log(values, step=step))

    def summary(self, values):
        self._safe(lambda: self.run.summary.update(values))

    def table(self, key, columns, rows):
        self._safe(
            lambda: self.run.log({key: self.wandb.Table(columns=columns, data=rows)})
        )

    def finish(self):
        self._safe(lambda: self.run.finish())


# --------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------
def parse_deadline(text):
    """ISO time (local) -> epoch seconds, or None for an empty string."""
    return datetime.fromisoformat(text).timestamp() if text else None


class WarmupCosine:
    """LambdaLR factor: linear warmup over warmup_steps, then cosine to final_ratio.

    mode "steps": progress = step / train_steps (run 4). mode "time": progress = wall-clock time since
    the end of the warmup / time left until `deadline` at that moment (§3.2), so the LR reaches its low
    end when the deadline stops the run.
    """

    def __init__(self, mode, warmup_steps, final_ratio, train_steps=None, deadline=None):
        assert mode in ("steps", "time")
        assert mode == "steps" or deadline is not None, "time mode needs a deadline"
        self.mode, self.warmup_steps, self.final_ratio = mode, warmup_steps, final_ratio
        self.train_steps, self.deadline = train_steps, deadline
        self.warm_end = None  # wall-clock time when the warmup ended

    def progress(self, step):
        if self.mode == "steps":
            return min(1.0, (step - self.warmup_steps) / (self.train_steps - self.warmup_steps))
        now = time.time()
        if self.warm_end is None:
            self.warm_end = now
        return min(1.0, max(0.0, (now - self.warm_end) / max(1.0, self.deadline - self.warm_end)))

    def __call__(self, step):
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        p = self.progress(step)
        return self.final_ratio + (1 - self.final_ratio) * 0.5 * (1 + math.cos(math.pi * p))


class LandCoverTask(L.LightningModule):
    def __init__(self, network, num_classes, hp, schedule, wb=None, log_every=100):
        super().__init__()
        self.network, self.hp, self.schedule, self.wb = network, hp, schedule, wb
        self.log_every = log_every
        self.train_accuracy = MulticlassAccuracy(num_classes, average="micro")
        self.val_accuracy = MulticlassAccuracy(num_classes, average="micro")

    def training_step(self, batch, batch_idx):
        coords, target = batch
        logits = self.network(coords)
        loss = F.cross_entropy(logits, target, label_smoothing=self.hp["label_smoothing"])
        self.train_accuracy(logits, target)
        self.log_dict({"train_loss": loss, "train_accuracy": self.train_accuracy})
        groups = self.optimizers().param_groups
        self.log("lr_grid", groups[0]["lr"])
        self.log("lr_mlp", groups[1]["lr"])
        if self.wb is not None and self.global_step % self.log_every == 0:
            acc = (logits.argmax(1) == target).float().mean()
            self.wb.log(
                {
                    "train/loss": float(loss),
                    "train/acc": float(acc),
                    "lr/grid": groups[0]["lr"],
                    "lr/mlp": groups[1]["lr"],
                },
                step=self.global_step,
            )
        return loss

    def validation_step(self, batch, batch_idx):
        coords, target = batch
        logits = self.network(coords)
        self.val_accuracy(logits, target)
        self.log_dict(
            {
                "val_loss": F.cross_entropy(logits, target),
                "val_accuracy": self.val_accuracy,
            }
        )

    def configure_optimizers(self):
        hp = self.hp
        mlp = list(self.network.mlp.parameters())
        optimizer = torch.optim.Adam(
            [
                {"params": [self.network.grid.table], "lr": hp["grid_learning_rate"], "weight_decay": 0.0},
                {"params": [p for p in mlp if p.ndim >= 2], "lr": hp["learning_rate"], "weight_decay": hp["weight_decay"]},
                {"params": [p for p in mlp if p.ndim < 2], "lr": hp["learning_rate"], "weight_decay": 0.0},
            ],
            betas=hp["betas"],
            eps=hp["eps"],
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self.schedule)
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]


class HardExampleReplay(L.Callback):
    """Hard-example replay (run 4) plus the task 04 additions.

    - Replay: every `hard_refresh` steps once replay is on, predict all training points and draw
      `hard_fraction` of each batch from the misclassified ones. Replay starts at step `hard_start`
      ("steps" mode) or once `hard_start_frac` of the time to `deadline` has passed ("time" mode).
    - Best-E snapshot (§2.2): after each refresh, if E <= best so far, copy the state dict to CPU
      (and save it to `best_path`, so a crash still leaves a model). One more refresh after the last
      step. At the end of training the best snapshot is loaded into the network.
    - Deadline (§2.2.1): at every `hard_refresh` boundary, if the next interval would end after
      `deadline`, stop training (the end-of-training refresh then picks the best weights).
    """

    def __init__(self, batches, hard_start, hard_refresh, mode="steps", hard_start_frac=0.5,
                 deadline=None, best_path=None, wb=None):
        self.batches, self.hard_start, self.hard_refresh = batches, hard_start, hard_refresh
        self.mode, self.hard_start_frac, self.deadline = mode, hard_start_frac, deadline
        self.best_path, self.wb = best_path, wb
        self.history = []  # (step, E)
        self.best_errors, self.best_step, self.best_state = None, None, None
        self.active_from = None  # first replay step
        self.stopped_early = False
        self.last_boundary = None  # (time, step) of the previous refresh boundary
        self.start_time = None

    def on_train_start(self, trainer, pl_module):
        self.start_time = time.time()

    @torch.no_grad()
    def refresh(self, network, step):
        was_training = network.training
        network.eval()
        wrong, offset = [], 0
        for coords, targets in zip(
            self.batches.coords.split(2**18), self.batches.targets.split(2**18)
        ):
            wrong.append((network(coords).argmax(1) != targets).nonzero().squeeze(1) + offset)
            offset += len(targets)
        network.train(was_training)
        hard = torch.cat(wrong)
        errors = len(hard)
        self.history.append((step, errors))
        improved = self.best_errors is None or errors <= self.best_errors
        if improved:
            self.best_errors, self.best_step = errors, step
            self.best_state = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
            if self.best_path is not None:
                torch.save(self.best_state, self.best_path)
        print(
            f"step {step}: {errors:,} misclassified training points "
            f"(best {self.best_errors:,} at step {self.best_step})",
            flush=True,
        )
        if self.wb is not None:
            self.wb.log(
                {"E": errors, "best_E": self.best_errors, "best_E_step": self.best_step,
                 "hard_set_size": errors},
                step=step,
            )
        return hard

    def replay_on(self, step):
        if self.mode == "steps":
            return step >= self.hard_start
        frac = (time.time() - self.start_time) / max(1.0, self.deadline - self.start_time)
        return frac >= self.hard_start_frac

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        step = trainer.global_step
        if step == 0 or step % self.hard_refresh:
            return
        now = time.time()
        # Deadline: stop if the next interval would end after it.
        if self.deadline is not None and self.last_boundary is not None:
            t0, s0 = self.last_boundary
            interval = (now - t0) / (step - s0) * self.hard_refresh
            if now + 1.1 * interval > self.deadline:
                self.stopped_early = True
                trainer.should_stop = True
                print(f"step {step}: deadline in {self.deadline - now:.0f} s, stopping", flush=True)
                return  # the end-of-training refresh follows
        if self.active_from is None and self.replay_on(step):
            self.active_from = step
            print(f"step {step}: hard-example replay on", flush=True)
        if self.active_from is not None:
            self.batches.hard = self.refresh(pl_module.network, step)
        self.last_boundary = (time.time(), step)

    def on_validation_end(self, trainer, pl_module):
        if self.wb is None or trainer.sanity_checking:
            return
        metrics = trainer.callback_metrics
        values = {f"val/{k[4:]}": float(metrics[k]) for k in ("val_loss", "val_accuracy") if k in metrics}
        if values:
            self.wb.log(values, step=trainer.global_step)

    def on_train_end(self, trainer, pl_module):
        network = pl_module.network
        self.refresh(network, trainer.global_step)  # final refresh after the last step
        self.batches.hard = self.batches.hard[:0]
        network.load_state_dict({k: v.to(next(network.parameters()).device) for k, v in self.best_state.items()})
        print(
            f"Loaded the best-E weights: E = {self.best_errors:,} at step {self.best_step} "
            f"(last step {trainer.global_step}, stopped early: {self.stopped_early})",
            flush=True,
        )


# --------------------------------------------------------------------------------------------
# ONNX: export, fp16 grid table (§4), E on all points (§2.3)
# --------------------------------------------------------------------------------------------
def export_onnx(model, path):
    program = torch.onnx.export(
        copy.deepcopy(model).cpu().eval(),
        (torch.zeros(2, 2),),
        input_names=["coords"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
        dynamo=True,
        external_data=False,
    )
    program.save(path, external_data=False)


def fp16_grid_table(src, dst):
    """Copy of `src` with its largest initializer (the grid table) stored as fp16 + Cast to fp32.

    Input and output stay fp32; the stored-value count does not change. Returns the table's name.
    """
    model = onnx.load(src)
    graph = model.graph
    table = max(graph.initializer, key=lambda t: math.prod(t.dims))
    assert table.data_type == onnx.TensorProto.FLOAT, table.data_type
    values = numpy_helper.to_array(table).astype(np.float16)
    name = table.name
    graph.initializer.remove(table)
    graph.initializer.append(numpy_helper.from_array(values, name=f"{name}__fp16"))
    cast = helper.make_node("Cast", [f"{name}__fp16"], [name], to=onnx.TensorProto.FLOAT,
                            name=f"{name}__cast")
    graph.node.insert(0, cast)
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    return name


def int8_grid_table(src, dst, mlp_fp16=False):
    """Copy of `src` with the grid table (largest initializer) stored as int8 with one absmax scale
    per feature column, restored to fp32 by DequantizeLinear(axis=1) at load time. The probe
    jobs/quant/quant_test.py found E unchanged (0 -> 0) for the t20f2-long snapshot.
    mlp_fp16: also store the other 2-D fp32 weights as fp16 + Cast. Returns the table's name."""
    model = onnx.load(src)
    graph = model.graph
    table = max(graph.initializer, key=lambda t: math.prod(t.dims))
    assert table.data_type == onnx.TensorProto.FLOAT, table.data_type
    values = numpy_helper.to_array(table).astype(np.float32)
    scale = (np.abs(values).max(0) / 127).astype(np.float32)
    scale[scale == 0] = 1.0
    q = np.clip(np.round(values / scale), -127, 127).astype(np.int8)
    name = table.name
    graph.initializer.remove(table)
    graph.initializer.extend([
        numpy_helper.from_array(q, name=f"{name}__int8"),
        numpy_helper.from_array(scale, name=f"{name}__scale"),
        numpy_helper.from_array(np.zeros(len(scale), np.int8), name=f"{name}__zero"),
    ])
    nodes = [helper.make_node("DequantizeLinear", [f"{name}__int8", f"{name}__scale", f"{name}__zero"],
                              [name], axis=1, name=f"{name}__dequant")]
    if mlp_fp16:
        for t in list(graph.initializer):
            if t.data_type == onnx.TensorProto.FLOAT and len(t.dims) == 2 and math.prod(t.dims) >= 1024:
                v = numpy_helper.to_array(t).astype(np.float16)
                graph.initializer.remove(t)
                graph.initializer.append(numpy_helper.from_array(v, name=f"{t.name}__fp16"))
                nodes.append(helper.make_node("Cast", [f"{t.name}__fp16"], [t.name],
                                              to=onnx.TensorProto.FLOAT, name=f"{t.name}__cast"))
    for n in reversed(nodes):
        graph.node.insert(0, n)
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    return name


def onnx_predict(path, coords, threads=2, chunk=2**16):
    """argmax of the ONNX model on every row of `coords` (numpy float32 [N, 2]) and the time it took
    (onnxruntime on the CPU with `threads` intra-op threads, like the server's check)."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["coords"]
    assert [o.name for o in session.get_outputs()] == ["logits"]
    start = time.perf_counter()
    out = [
        session.run(["logits"], {"coords": coords[i : i + chunk]})[0].argmax(1)
        for i in range(0, len(coords), chunk)
    ]
    return np.concatenate(out), time.perf_counter() - start
