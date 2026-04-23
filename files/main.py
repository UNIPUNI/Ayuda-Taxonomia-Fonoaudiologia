"""
main.py — Punto de entrada del proyecto RNN.

Modos de uso:
  python main.py                              # entrenamiento completo
  python main.py --preset clasificacion_rapida        # subset 2000, rapido
  python main.py --subset 3000 --epochs 5             # subset custom
  python main.py --resume                     # retoma desde checkpoint
  python main.py --test-only                  # evalua checkpoint guardado
  python main.py --infer "great movie!"       # prediccion sobre texto libre
"""

import argparse
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from configuracion import Config, get_config, seed_everything
from entrenamiento import entrenar, evaluate, load_checkpoint
from modelo_profesional import MejorRNN


# ══════════════════════════════════════════════════════════════════
#  VOCABULARIO
# ══════════════════════════════════════════════════════════════════

def tokenize(text: str) -> list[str]:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return text.split()


class Vocabulary:
    PAD = 0
    UNK = 1

    def __init__(self, max_size: int, min_freq: int = 1):
        self.max_size  = max_size
        self.min_freq  = min_freq
        self.word2idx: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}

    def build(self, texts: list[str]):
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize(text))

        for word, freq in counter.most_common():
            if freq < self.min_freq or len(self.word2idx) >= self.max_size:
                break
            self.word2idx[word] = len(self.word2idx)

        kept  = sum(f for w, f in counter.items() if w in self.word2idx)
        total = sum(counter.values())
        print(f"Vocabulario: {len(self.word2idx):,} tokens | cobertura: {kept/max(total,1):.2%}")

    def encode(self, text: str, max_len: int) -> list[int]:
        tokens = tokenize(text)[:max_len]
        return [self.word2idx.get(t, self.UNK) for t in tokens] or [self.UNK]

    def save(self, path: str):
        import json
        Path(path).write_text(
            json.dumps({"word2idx": self.word2idx,
                        "max_size": self.max_size,
                        "min_freq": self.min_freq}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        import json
        data  = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = cls(data["max_size"], data["min_freq"])
        vocab.word2idx = {k: int(v) for k, v in data["word2idx"].items()}
        print(f"Vocabulario cargado: {len(vocab):,} tokens desde '{path}'")
        return vocab

    def __len__(self) -> int:
        return len(self.word2idx)


# ══════════════════════════════════════════════════════════════════
#  DATASET Y DATALOADER
# ══════════════════════════════════════════════════════════════════

def encode_batch(batch: dict, vocab: Vocabulary, max_len: int) -> dict:
    ids, lens = [], []
    for text in batch["text"]:
        enc = vocab.encode(text, max_len)
        ids.append(enc)
        lens.append(len(enc))
    return {"input_ids": ids, "length": lens}


def collate_batch(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs    = [torch.tensor(item["input_ids"], dtype=torch.long) for item in batch]
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    labels  = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    padded  = pad_sequence(seqs, batch_first=True, padding_value=Vocabulary.PAD)
    return padded, lengths, labels


def build_loader(dataset, batch_size: int, shuffle: bool, cfg: Config) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size        = batch_size,
        shuffle           = shuffle,
        num_workers       = cfg.num_workers,
        pin_memory        = cfg.pin_memory,
        persistent_workers= cfg.num_workers > 0,
        collate_fn        = collate_batch,
    )


def preparar_imdb(cfg: Config):
    from datasets import load_dataset

    print("\nCargando IMDB...")
    imdb = load_dataset("imdb")

    try:
        splits = imdb["train"].train_test_split(
            test_size=cfg.val_size, seed=cfg.seed, stratify_by_column="label"
        )
    except (TypeError, ValueError):
        print("Aviso: split sin estratificar.")
        splits = imdb["train"].train_test_split(test_size=cfg.val_size, seed=cfg.seed)

    train_raw = splits["train"]
    valid_raw = splits["test"]
    test_raw  = imdb["test"]

    # Modo rapido: recortar dataset
    if cfg.is_quick_mode:
        n      = cfg.subset_size
        n_val  = max(int(n * cfg.val_size), 100)
        n_test = max(n, 500)
        train_raw = train_raw.select(range(min(n, len(train_raw))))
        valid_raw = valid_raw.select(range(min(n_val, len(valid_raw))))
        test_raw  = test_raw.select(range(min(n_test, len(test_raw))))
        print(f"[MODO RAPIDO] train={len(train_raw)} valid={len(valid_raw)} test={len(test_raw)}")

    vocab = Vocabulary(cfg.max_vocab, min_freq=cfg.min_freq)
    vocab.build(train_raw["text"])
    vocab.save(cfg.vocab_path)

    def map_split(split, name):
        return split.map(
            lambda b: encode_batch(b, vocab, cfg.max_len),
            batched=True,
            remove_columns=["text"],
            desc=f"Tokenizando {name}",
        )

    train_ds = map_split(train_raw, "train")
    valid_ds = map_split(valid_raw, "valid")
    test_ds  = map_split(test_raw,  "test")

    print(f"Splits -> train: {len(train_ds):,} | valid: {len(valid_ds):,} | test: {len(test_ds):,}")
    return train_ds, valid_ds, test_ds, vocab


# ══════════════════════════════════════════════════════════════════
#  INFERENCIA
# ══════════════════════════════════════════════════════════════════

@torch.no_grad()
def predecir(text: str, modelo: MejorRNN, vocab: Vocabulary, cfg: Config) -> dict:
    modelo.eval()
    ids     = vocab.encode(text, cfg.max_len)
    x       = torch.tensor([ids],       dtype=torch.long,  device=cfg.device)
    lengths = torch.tensor([len(ids)],  dtype=torch.long,  device=cfg.device)

    logits, weights = modelo(x, lengths)
    probs = F.softmax(logits, dim=-1)[0]
    label = int(probs.argmax().item())

    # Top tokens por peso de atencion
    tokens      = tokenize(text)[:cfg.max_len]
    w           = weights[0, :len(tokens)].cpu().tolist()
    top_tokens  = sorted(zip(tokens, w), key=lambda t: t[1], reverse=True)[:5]

    return {
        "texto":        (text[:80] + "...") if len(text) > 80 else text,
        "sentimiento":  "positivo" if label == 1 else "negativo",
        "confianza":    f"{probs[label].item() * 100:.1f}%",
        "prob_neg":     f"{probs[0].item() * 100:.1f}%",
        "prob_pos":     f"{probs[1].item() * 100:.1f}%",
        "top_tokens":   top_tokens,
    }


def _print_prediccion(r: dict):
    s = "+" if r["sentimiento"] == "positivo" else "-"
    print(f"  [{s}] {r['sentimiento'].upper():10s} {r['confianza']:>6s} "
          f"(neg={r['prob_neg']} pos={r['prob_pos']})  \"{r['texto']}\"")
    top = ", ".join(f"{t}({w:.2f})" for t, w in r["top_tokens"])
    print(f"      atencion: {top}")


# ══════════════════════════════════════════════════════════════════
#  MODOS
# ══════════════════════════════════════════════════════════════════

def modo_entrenar(cfg: Config, resume: bool):
    seed_everything(cfg.seed)
    train_ds, valid_ds, test_ds, vocab = preparar_imdb(cfg)

    train_loader = build_loader(train_ds, cfg.batch_size,       shuffle=True,  cfg=cfg)
    valid_loader = build_loader(valid_ds, cfg.batch_size * 2,   shuffle=False, cfg=cfg)
    test_loader  = build_loader(test_ds,  cfg.batch_size * 2,   shuffle=False, cfg=cfg)

    modelo = MejorRNN(cfg, vocab_size=len(vocab)).to(cfg.device)
    print(modelo)
    print(modelo.parameter_summary())

    start_epoch = 1
    if resume and Path(cfg.checkpoint_path).exists():
        ckpt = load_checkpoint(cfg.checkpoint_path, modelo)
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Retomando desde epoch {start_epoch}")

    modelo = entrenar(
        modelo, train_loader, valid_loader, cfg,
        vocab_state=vocab.word2idx,
        start_epoch=start_epoch,
    )

    # Evaluacion final en test
    test_loss, test_acc, test_f1 = evaluate(modelo, test_loader, cfg)
    print(f"\nTest final -> loss={test_loss:.4f} | acc={test_acc:.4f} | f1={test_f1:.4f}")

    cfg.save("config.json")
    _modo_demo(modelo, vocab, cfg)


def modo_test_only(cfg: Config):
    """Evalua el checkpoint guardado sobre el test set."""
    if not Path(cfg.checkpoint_path).exists():
        print(f"No se encontro checkpoint en '{cfg.checkpoint_path}'")
        return

    vocab = Vocabulary.load(cfg.vocab_path)
    modelo = MejorRNN(cfg, vocab_size=len(vocab)).to(cfg.device)
    load_checkpoint(cfg.checkpoint_path, modelo)

    from datasets import load_dataset
    test_raw = load_dataset("imdb", split="test")
    test_ds  = test_raw.map(
        lambda b: encode_batch(b, vocab, cfg.max_len),
        batched=True, remove_columns=["text"], desc="Tokenizando test",
    )
    test_loader = build_loader(test_ds, cfg.batch_size * 2, shuffle=False, cfg=cfg)
    loss, acc, f1 = evaluate(modelo, test_loader, cfg)
    print(f"\nTest -> loss={loss:.4f} | acc={acc:.4f} | f1={f1:.4f}")


def modo_infer(texto: str, cfg: Config):
    """Prediccion sobre texto libre usando el checkpoint guardado."""
    if not Path(cfg.checkpoint_path).exists():
        print(f"No se encontro checkpoint en '{cfg.checkpoint_path}'")
        return
    if not Path(cfg.vocab_path).exists():
        print(f"No se encontro vocab en '{cfg.vocab_path}'")
        return

    vocab  = Vocabulary.load(cfg.vocab_path)
    modelo = MejorRNN(cfg, vocab_size=len(vocab)).to(cfg.device)
    load_checkpoint(cfg.checkpoint_path, modelo)

    r = predecir(texto, modelo, vocab, cfg)
    print("\nPrediccion:")
    _print_prediccion(r)


def _modo_demo(modelo: MejorRNN, vocab: Vocabulary, cfg: Config):
    ejemplos = [
        "This movie was absolutely fantastic! Great acting and story.",
        "Terrible film. Boring, predictable and a complete waste of time.",
        "It was okay, nothing special but not bad either.",
        "One of the best performances I have ever seen in my life.",
        "I fell asleep halfway through. Utterly disappointing.",
    ]
    print("\nPredicciones de ejemplo")
    print("-" * 60)
    for texto in ejemplos:
        r = predecir(texto, modelo, vocab, cfg)
        _print_prediccion(r)


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="RNN — clasificacion de sentimiento")
    p.add_argument("--preset",    default="clasificacion_texto",
                   help="Preset de configuracion (default: clasificacion_texto)")
    p.add_argument("--epochs",    type=int,   default=None)
    p.add_argument("--lr",        type=float, default=None)
    p.add_argument("--subset",    type=int,   default=None,
                   help="Usar N ejemplos para pruebas rapidas (0=completo)")
    p.add_argument("--resume",    action="store_true",
                   help="Retomar entrenamiento desde el ultimo checkpoint")
    p.add_argument("--test-only", action="store_true",
                   help="Solo evaluar el checkpoint, sin entrenar")
    p.add_argument("--infer",     type=str,   default=None,
                   help="Texto a clasificar (requiere checkpoint guardado)")
    return p.parse_args()


def main():
    args     = parse_args()
    overrides = {}
    if args.epochs is not None:
        overrides["epochs"]      = args.epochs
    if args.lr is not None:
        overrides["lr"]          = args.lr
    if args.subset is not None:
        overrides["subset_size"] = args.subset

    cfg = get_config(args.preset, **overrides)
    cfg.show()

    if args.infer:
        modo_infer(args.infer, cfg)
    elif args.test_only:
        modo_test_only(cfg)
    else:
        modo_entrenar(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
