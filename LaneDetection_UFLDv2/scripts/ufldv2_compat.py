"""Prepara el import del repo UFLD v2 (submodulo) para poder usarlo desde
nuestros scripts sin instalarlo como paquete, y sin arrastrar NVIDIA DALI /
my_interp (solo se usan en el data loader de entrenamiento original, que aqui
se reemplaza por uno propio -- ver utils.common.py: "from data.dali_data
import TrainCollect" a nivel de modulo). Importar esto ANTES que cualquier
cosa de "model." o "utils." del repo."""
import os
import sys
import types

UFLDV2_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "Ultra-Fast-Lane-Detection-v2")
)


def setup():
    if UFLDV2_ROOT not in sys.path:
        sys.path.insert(0, UFLDV2_ROOT)
    if "data.dali_data" not in sys.modules:
        stub = types.ModuleType("data.dali_data")
        stub.TrainCollect = None
        sys.modules["data.dali_data"] = stub
    return UFLDV2_ROOT


setup()

import importlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from utils.config import Config  # noqa: E402


def build_cfg(config_path):
    """Replica utils.common.merge_config() pero sin pasar por argparse. Usado
    tanto en inferencia (extract_lane_error.py) como en fine-tuning
    (train_finetune.py) -- DEBE dar el mismo row_anchor/col_anchor en ambos
    casos, por eso vive en un solo lugar."""
    cfg = Config.fromfile(config_path)
    if cfg.dataset == "CULane":
        cfg.row_anchor = np.linspace(0.42, 1, cfg.num_row)
        cfg.col_anchor = np.linspace(0, 1, cfg.num_col)
    elif cfg.dataset == "Tusimple":
        cfg.row_anchor = np.linspace(160, 710, cfg.num_row) / 720
        cfg.col_anchor = np.linspace(0, 1, cfg.num_col)
    elif cfg.dataset == "CurveLanes":
        cfg.row_anchor = np.linspace(0.4, 1, cfg.num_row)
        cfg.col_anchor = np.linspace(0, 1, cfg.num_col)
    else:
        raise NotImplementedError(f"dataset no soportado: {cfg.dataset}")
    return cfg


def build_model(cfg, device):
    """Igual que utils.common.get_model(cfg), pero sin forzar .cuda() a ciegas
    (el repo original llama parsingNet(...).cuda() de forma incondicional)."""
    module = importlib.import_module("model.model_" + cfg.dataset.lower())
    net = module.parsingNet(
        pretrained=False,
        backbone=cfg.backbone,
        num_grid_row=cfg.num_cell_row,
        num_cls_row=cfg.num_row,
        num_grid_col=cfg.num_cell_col,
        num_cls_col=cfg.num_col,
        num_lane_on_row=cfg.num_lanes,
        num_lane_on_col=cfg.num_lanes,
        use_aux=cfg.use_aux,
        input_height=cfg.train_height,
        input_width=cfg.train_width,
        fc_norm=cfg.fc_norm,
    )
    return net.to(device)


def load_weights(net, weights_path, device, strict=False):
    state_dict = torch.load(weights_path, map_location=device)["model"]
    compatible = {}
    for k, v in state_dict.items():
        compatible[k[7:] if k.startswith("module.") else k] = v
    missing, unexpected = net.load_state_dict(compatible, strict=strict)
    if missing:
        print(f"[WARN] claves faltantes al cargar pesos: {len(missing)}")
    if unexpected:
        print(f"[WARN] claves inesperadas en el checkpoint: {len(unexpected)}")
    return net
