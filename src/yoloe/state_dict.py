"""
Read the state_dict out of a YOLOE checkpoint, without the ultralytics package.

An original .pt file is a pickled model object, so it refers to classes such as
`ultralytics.nn.tasks.YOLOESegModel`. Only the tensors inside are needed, so empty nn.Module
classes with the same names stand in for them. The object is rebuilt, its state_dict is taken,
and forward is never run.

Each step is its own function, so the result of any step can be used directly.

  referenced_classes(path)   file -> names of the classes it refers to   (does not open the file)
  read_checkpoint(path)      file -> checkpoint contents as stored        (a dict holding the model object)
  extract_state_dict(ckpt)   checkpoint contents -> {name: float32 tensor}
  read_state_dict(path)      all of the above in one call

Standalone: needs torch only, no imports from the rest of the package.
Run scripts/state_dict.py to summarize one file or save its state_dict.

Files are always opened with weights_only=True (safe mode). A file that refers to a class
outside torch.nn / ultralytics.nn is not opened.
"""

import argparse
import importlib

import torch
import torch.nn as nn

TORCH_PREFIX = "torch.nn.modules."
STUB_PREFIX = "ultralytics.nn."


def referenced_classes(path):
    """Return the sorted names of the classes the checkpoint refers to. Raise if any is outside the allowed packages."""
    names = sorted(torch.serialization.get_unsafe_globals_in_checkpoint(str(path)))
    rejected = [n for n in names if not n.startswith((TORCH_PREFIX, STUB_PREFIX))]
    if rejected:
        raise RuntimeError(f"checkpoint refers to classes outside the allowed packages: {rejected}")
    return names


def _resolve(name):
    """Class name -> class. torch names give the real class, ultralytics names give an empty class of the same name."""
    module_name, _, attr = name.rpartition(".")
    if name.startswith(TORCH_PREFIX):
        return getattr(importlib.import_module(module_name), attr)
    # Only a container for parameters and buffers.
    return type(attr, (nn.Module,), {"__module__": module_name})


def read_checkpoint(path):
    """
    Return the contents of a checkpoint file as stored.

    An original YOLOE checkpoint gives {'model': model object, 'ema': ..., 'epoch': ..., ...}.
    A file saved as a state_dict gives {name: tensor}.
    """
    classes = [_resolve(name) for name in referenced_classes(path)]
    with torch.serialization.safe_globals(classes):
        return torch.load(str(path), map_location="cpu", weights_only=True)


def _find_model(ckpt):
    """Pick the model object from a checkpoint dict: 'ema' if present, otherwise 'model'."""
    for key in ("ema", "model"):
        if isinstance(ckpt.get(key), nn.Module):
            return ckpt[key]
    raise RuntimeError(f"no model found in checkpoint (keys: {sorted(ckpt)})")


def extract_state_dict(ckpt):
    """Take {name: float32 tensor} out of the result of read_checkpoint()."""
    is_state_dict = all(isinstance(v, torch.Tensor) for v in ckpt.values())
    state = ckpt if is_state_dict else _find_model(ckpt).state_dict()
    return {name: tensor.detach().float() for name, tensor in state.items()}


def read_state_dict(path):
    """Return {name: float32 tensor} from a checkpoint file."""
    return extract_state_dict(read_checkpoint(path))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read the state_dict from a checkpoint file and print a summary.")
    ap.add_argument("path", help="checkpoint file (.pt)")
    ap.add_argument("--list", action="store_true", help="print the name and shape of every tensor")
    ap.add_argument("--classes", action="store_true", help="print the names of the classes the file refers to")
    ap.add_argument("--save", metavar="PATH", help="save the state_dict to this path")
    args = ap.parse_args(argv)

    if args.classes:
        print("\n".join(referenced_classes(args.path)))
        return
    state = read_state_dict(args.path)
    if args.list:
        for name, tensor in state.items():
            print(name, list(tensor.shape))
    print(f"[state_dict] {args.path}: {len(state)} tensors, {sum(t.numel() for t in state.values()):,} values")
    if args.save:
        torch.save(state, args.save)
        print(f"[saved] {args.save}")


if __name__ == "__main__":
    main()
