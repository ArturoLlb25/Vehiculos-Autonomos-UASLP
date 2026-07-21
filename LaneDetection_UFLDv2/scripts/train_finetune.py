"""
train_finetune.py
==================
Fine-tuning de UFLD v2 sobre el dataset propio anotado con annotate_lanes.py,
SIN NVIDIA DALI ni my_interp (ver ufldv2_compat.py y dataset_finetune.py para
el porque). Reutiliza arquitectura/perdidas/optimizador del repo original
(utils.common, utils.factory, utils.metrics), que son PyTorch puro.

Uso tipico (fine-tuning desde los pesos preentrenados de CULane):
    python train_finetune.py ^
        --config ../Ultra-Fast-Lane-Detection-v2/configs/culane_res18.py ^
        --init-weights ../weights/culane_res18.pth ^
        --images-dir ../dataset/images ^
        --annotations ../dataset/annotations.json ^
        --out ../weights/culane_res18_uaslp_finetuned.pth ^
        --epochs 80 --batch-size 4 --lr 0.002
"""
import argparse
import datetime
import os

import torch
from torch.utils.data import DataLoader

import ufldv2_compat
from ufldv2_compat import build_cfg, build_model, load_weights

from dataset_finetune import LaneFinetuneDataset, load_dataset_entries, split_train_val

from utils.common import inference, calc_loss  # noqa: E402
from utils.factory import get_optimizer, get_scheduler, get_loss_dict, get_metric_dict  # noqa: E402
from utils.metrics import update_metrics, reset_metrics  # noqa: E402
from utils.dist_utils import DistSummaryWriter  # noqa: E402


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


class NullLogger:
    """utils.common.calc_loss() llama logger.add_scalar(...) sin chequear None
    cada 20 pasos -- se usa esto en vez de None durante validacion para no
    crashear, y para no mezclar las perdidas de val con las de train bajo el
    mismo tag de TensorBoard."""

    def add_scalar(self, *args, **kwargs):
        pass


_NULL_LOGGER = NullLogger()


def run_epoch(net, loader, cfg, device, loss_dict, metric_dict, optimizer=None, scheduler=None,
              logger=None, epoch=0, global_step0=0, log_every=10):
    training = optimizer is not None
    net.train() if training else net.eval()
    reset_metrics(metric_dict)

    total_loss = 0.0
    n_batches = 0
    global_step = global_step0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for b_idx, batch in enumerate(loader):
            batch = to_device(batch, device)
            results = inference(net, batch, cfg.dataset)
            loss = calc_loss(loss_dict, results, logger, global_step, epoch)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step(global_step)

            update_metrics(metric_dict, results)
            total_loss += float(loss)
            n_batches += 1
            global_step += 1

            if training and log_every and b_idx % log_every == 0:
                print(f"  [epoch {epoch}] batch {b_idx+1}/{len(loader)}  loss={float(loss):.4f}")

    metrics_summary = {name: op.get() for name, op in zip(metric_dict["name"], metric_dict["op"])}
    avg_loss = total_loss / max(n_batches, 1)
    return avg_loss, metrics_summary, global_step


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--init-weights", default=None, help="checkpoint preentrenado del cual partir (transfer learning)")
    p.add_argument("--images-dir", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--out", required=True, help="ruta del mejor checkpoint (segun perdida de validacion)")
    p.add_argument("--out-last", default=None, help="ruta del checkpoint del ultimo epoch (por defecto: <out>.last.pth)")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--optimizer", default="Adam", choices=["Adam", "SGD"])
    p.add_argument("--scheduler", default="cos", choices=["cos", "multi"])
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-dir", default=None)
    p.add_argument("--device", default=None, choices=["cuda", "cpu"])
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    cfg = build_cfg(args.config)
    cfg.batch_size = args.batch_size
    cfg.epoch = args.epochs
    cfg.learning_rate = args.lr
    cfg.optimizer = args.optimizer
    cfg.scheduler = args.scheduler
    cfg.weight_decay = cfg.weight_decay or 1e-4
    cfg.momentum = cfg.momentum or 0.9
    cfg.warmup = "linear"
    cfg.warmup_iters = 20
    cfg.steps = [int(args.epochs * 0.6), int(args.epochs * 0.85)]

    data, filenames = load_dataset_entries(args.annotations)
    if len(filenames) < 10:
        raise RuntimeError(
            f"solo hay {len(filenames)} frames anotados utilizables en {args.annotations}. "
            "Anota mas frames con annotate_lanes.py antes de entrenar."
        )
    train_files, val_files = split_train_val(filenames, args.val_fraction, seed=args.seed)
    print(f"[INFO] dataset: {len(filenames)} frames anotados -> {len(train_files)} train / {len(val_files)} val")

    train_ds = LaneFinetuneDataset(args.images_dir, data, train_files, cfg, augment=True, seed=args.seed)
    val_ds = LaneFinetuneDataset(args.images_dir, data, val_files, cfg, augment=False, seed=args.seed)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                               num_workers=args.num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                             num_workers=args.num_workers)

    net = build_model(cfg, device)
    if args.init_weights:
        print(f"[INFO] cargando pesos iniciales desde {args.init_weights}")
        load_weights(net, args.init_weights, device, strict=False)

    optimizer = get_optimizer(net, cfg)
    scheduler = get_scheduler(optimizer, cfg, iters_per_epoch=len(train_loader))
    loss_dict = get_loss_dict(cfg)
    metric_dict = get_metric_dict(cfg)

    log_dir = args.log_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.out)), "finetune_logs",
        datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    os.makedirs(log_dir, exist_ok=True)
    logger = DistSummaryWriter(log_dir)
    print(f"[INFO] logs de tensorboard en: {log_dir}")

    out_last = args.out_last or (os.path.splitext(args.out)[0] + ".last.pth")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    best_val_loss = float("inf")
    global_step = 0
    for epoch in range(args.epochs):
        train_loss, train_metrics, global_step = run_epoch(
            net, train_loader, cfg, device, loss_dict, metric_dict,
            optimizer=optimizer, scheduler=scheduler, logger=logger,
            epoch=epoch, global_step0=global_step,
        )
        val_loss, val_metrics, _ = run_epoch(
            net, val_loader, cfg, device, loss_dict, metric_dict,
            optimizer=None, scheduler=None, logger=_NULL_LOGGER, epoch=epoch, global_step0=global_step,
        )

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"[epoch {epoch+1}/{args.epochs}] lr={lr_now:.2e}  "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f}  "
              f"val_top1={val_metrics['top1']:.3f} val_ext_row={val_metrics['ext_row']:.3f} "
              f"val_ext_col={val_metrics['ext_col']:.3f}")
        logger.add_scalar("epoch/train_loss", train_loss, epoch)
        logger.add_scalar("epoch/val_loss", val_loss, epoch)
        for k, v in val_metrics.items():
            logger.add_scalar(f"epoch_val/{k}", v, epoch)

        torch.save({"model": net.state_dict()}, out_last)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model": net.state_dict()}, args.out)
            print(f"  -> nuevo mejor val_loss, guardado en {args.out}")

    logger.close()
    print(f"[INFO] listo. mejor checkpoint: {args.out} (val_loss={best_val_loss:.4f})  ultimo: {out_last}")


if __name__ == "__main__":
    main()
