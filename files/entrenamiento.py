"""
entrenamiento.py — Bucle de entrenamiento, evaluacion y checkpointing.
"""

import time

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from configuracion import Config
from modelo_profesional import MejorRNN


# ── Metricas ──────────────────────────────────────────────────────

def _update_cm(matrix: torch.Tensor, targets: torch.Tensor, preds: torch.Tensor, n: int):
    flat    = targets.detach().cpu() * n + preds.detach().cpu()
    matrix += torch.bincount(flat, minlength=n * n).view(n, n)


def _metrics(matrix: torch.Tensor) -> tuple[float, float]:
    total    = matrix.sum().item()
    accuracy = matrix.diag().sum().item() / max(total, 1)
    m        = matrix.float()
    prec     = m.diag() / m.sum(0).clamp(min=1.0)
    rec      = m.diag() / m.sum(1).clamp(min=1.0)
    f1       = (2 * prec * rec / (prec + rec).clamp(min=1e-8)).mean().item()
    return accuracy, f1


def print_confusion_matrix(matrix: torch.Tensor, class_names: list[str]):
    n    = len(class_names)
    col  = max(len(c) for c in class_names) + 2
    head = " " * (col + 2) + "".join(f"{c:>{col}}" for c in class_names)
    print(head)
    for i, name in enumerate(class_names):
        row = f"  {name:<{col}}" + "".join(f"{matrix[i,j].item():>{col}}" for j in range(n))
        print(row)


# ── Train epoch ───────────────────────────────────────────────────

def train_epoch(
    modelo:    MejorRNN,
    loader:    DataLoader,
    optimizer: AdamW,
    scheduler: OneCycleLR,
    scaler:    torch.amp.GradScaler,
    cfg:       Config,
) -> tuple[float, float, float, float, float]:
    """Devuelve (loss, accuracy, f1, grad_norm_avg, lr_final)."""
    modelo.train()
    total_loss  = 0.0
    total_items = 0
    total_gnorm = 0.0
    n_steps     = 0
    confusion   = torch.zeros(cfg.num_classes, cfg.num_classes, dtype=torch.long)
    amp_enabled = cfg.use_amp and cfg.device_type == "cuda"

    for step, (x, lengths, y) in enumerate(loader, 1):
        x       = x.to(cfg.device)
        lengths = lengths.to(cfg.device)
        y       = y.to(cfg.device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=cfg.device_type, enabled=amp_enabled):
            logits, _ = modelo(x, lengths)
            loss = F.cross_entropy(logits, y, label_smoothing=cfg.label_smoothing)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(modelo.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(modelo.parameters(), cfg.grad_clip)
            optimizer.step()

        scheduler.step()

        preds = logits.argmax(1)
        _update_cm(confusion, y, preds, cfg.num_classes)
        bs          = x.size(0)
        total_loss  += loss.item() * bs
        total_items += bs
        total_gnorm += gnorm.item()
        n_steps     += 1

        if cfg.log_interval > 0 and step % cfg.log_interval == 0:
            acc, _ = _metrics(confusion)
            lr     = scheduler.get_last_lr()[0]
            print(f"    step {step:>4d}/{len(loader)} | "
                  f"loss={total_loss/total_items:.4f} acc={acc:.4f} lr={lr:.2e}")

    acc, f1  = _metrics(confusion)
    avg_gnorm = total_gnorm / max(n_steps, 1)
    lr_final  = scheduler.get_last_lr()[0]
    return total_loss / max(total_items, 1), acc, f1, avg_gnorm, lr_final


# ── Evaluate ──────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    modelo: MejorRNN,
    loader: DataLoader,
    cfg:    Config,
) -> tuple[float, float, float]:
    """Devuelve (loss, accuracy, f1)."""
    modelo.eval()
    total_loss  = 0.0
    total_items = 0
    confusion   = torch.zeros(cfg.num_classes, cfg.num_classes, dtype=torch.long)
    amp_enabled = cfg.use_amp and cfg.device_type == "cuda"

    for x, lengths, y in loader:
        x       = x.to(cfg.device)
        lengths = lengths.to(cfg.device)
        y       = y.to(cfg.device)

        with torch.amp.autocast(device_type=cfg.device_type, enabled=amp_enabled):
            logits, _ = modelo(x, lengths)
            loss = F.cross_entropy(logits, y)

        _update_cm(confusion, y, logits.argmax(1), cfg.num_classes)
        total_loss  += loss.item() * x.size(0)
        total_items += x.size(0)

    acc, f1 = _metrics(confusion)
    return total_loss / max(total_items, 1), acc, f1


# ── Checkpoint ────────────────────────────────────────────────────

def save_checkpoint(
    modelo:       MejorRNN,
    optimizer:    AdamW,
    epoch:        int,
    best_val_acc: float,
    cfg:          Config,
    vocab_state:  dict | None = None,
):
    """
    Guarda modelo, optimizer, config y vocab en un solo archivo.
    Incluir vocab permite hacer inferencia sin recargar el dataset.
    """
    payload = {
        "epoch":        epoch,
        "best_val_acc": best_val_acc,
        "model":        modelo.state_dict(),
        "optimizer":    optimizer.state_dict(),
        "config":       {k: v for k, v in cfg.__dict__.items()},
    }
    if vocab_state is not None:
        payload["vocab"] = vocab_state
    torch.save(payload, cfg.checkpoint_path)
    print(f"  checkpoint guardado -> {cfg.checkpoint_path}  (epoch {epoch})")


def load_checkpoint(
    path:      str,
    modelo:    MejorRNN,
    optimizer: AdamW | None = None,
    map_location: str = "cpu",
) -> dict:
    """
    Carga checkpoint. Devuelve el dict completo para acceder a vocab/config.
    """
    ckpt = torch.load(path, map_location=map_location)
    modelo.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    epoch = ckpt.get("epoch", "?")
    acc   = ckpt.get("best_val_acc", 0.0)
    print(f"Checkpoint cargado desde '{path}' | epoch={epoch} | best_val_acc={acc:.4f}")
    return ckpt


# ── Loop principal ────────────────────────────────────────────────

def _is_better(val_acc, val_loss, best_acc, best_loss) -> bool:
    if val_acc > best_acc + 1e-4:
        return True
    if abs(val_acc - best_acc) <= 1e-4 and val_loss < best_loss - 1e-4:
        return True
    return False


def entrenar(
    modelo:       MejorRNN,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    cfg:          Config,
    vocab_state:  dict | None = None,
    start_epoch:  int = 1,
) -> MejorRNN:
    """
    Entrena el modelo con early stopping y devuelve los mejores pesos.

    Args:
        vocab_state: word2idx del Vocabulary para guardar en el checkpoint
        start_epoch: epoch desde la que retomar (util al resumir entrenamiento)
    """
    modelo = modelo.to(cfg.device)

    # torch.compile acelera ~10-20% en GPU (PyTorch >= 2.0)
    if cfg.compile_model and hasattr(torch, "compile"):
        print("Compilando modelo con torch.compile()...")
        modelo = torch.compile(modelo)

    # ── Optimizador ───────────────────────────────────────────────
    decay, no_decay = [], []
    for name, param in modelo.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)

    optimizer = AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr,
    )

    # ── Scheduler ─────────────────────────────────────────────────
    remaining_epochs = cfg.epochs - start_epoch + 1
    scheduler = OneCycleLR(
        optimizer,
        max_lr            = cfg.lr,
        steps_per_epoch   = max(len(train_loader), 1),
        epochs            = remaining_epochs,
        pct_start         = cfg.pct_warmup,
        anneal_strategy   = "cos",
        div_factor        = 25.0,
        final_div_factor  = 100.0,
    )

    # FIX: no pasar device= para compatibilidad con PyTorch < 2.3
    scaler = torch.amp.GradScaler(enabled=cfg.use_amp and cfg.device_type == "cuda")

    best_val_acc  = 0.0
    best_val_loss = float("inf")
    best_epoch    = start_epoch
    patience      = 0

    header = (f"\n{'epoca':>5}  {'tr_loss':>8}  {'tr_acc':>7}  {'tr_f1':>7}  "
              f"{'val_loss':>8}  {'val_acc':>7}  {'val_f1':>7}  "
              f"{'gnorm':>6}  {'lr':>8}  {'t':>6}")
    print(header)
    print("-" * len(header))

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()

        tr_loss, tr_acc, tr_f1, gnorm, lr = train_epoch(
            modelo, train_loader, optimizer, scheduler, scaler, cfg
        )
        val_loss, val_acc, val_f1 = evaluate(modelo, val_loader, cfg)

        elapsed  = time.time() - t0
        improved = _is_better(val_acc, val_loss, best_val_acc, best_val_loss)
        marker   = " *" if improved else ""

        print(
            f"  {epoch:>3d}  {tr_loss:>8.4f}  {tr_acc:>7.4f}  {tr_f1:>7.4f}  "
            f"{val_loss:>8.4f}  {val_acc:>7.4f}  {val_f1:>7.4f}  "
            f"{gnorm:>6.2f}  {lr:>8.2e}  {elapsed:>5.0f}s{marker}"
        )

        if improved:
            best_val_acc  = val_acc
            best_val_loss = val_loss
            best_epoch    = epoch
            patience      = 0
            save_checkpoint(modelo, optimizer, epoch, best_val_acc, cfg, vocab_state)
        else:
            patience += 1
            if patience >= cfg.early_stopping_patience:
                print(f"\nEarly stopping en epoch {epoch} "
                      f"(sin mejora por {cfg.early_stopping_patience} epocas).")
                break

    print(f"\nMejor validacion -> epoch={best_epoch} "
          f"acc={best_val_acc:.4f} loss={best_val_loss:.4f}")

    load_checkpoint(cfg.checkpoint_path, modelo)
    return modelo
