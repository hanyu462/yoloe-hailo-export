"""
YOLOE 체크포인트에서 state_dict 를 읽는다. ultralytics 패키지가 필요 없다.

원본 .pt 는 모델 객체를 통째로 pickle 한 것이라 `ultralytics.nn.tasks.YOLOESegModel` 같은
클래스를 참조한다. 여기서 필요한 것은 그 안의 텐서뿐이므로, 같은 이름을 가진 빈 nn.Module
클래스를 대신 넣어 객체를 복원한 뒤 state_dict 만 꺼낸다. forward 는 실행하지 않는다.

단계마다 함수가 하나씩 있고, 각 단계의 결과를 따로 받아 볼 수 있다.

  referenced_classes(path)   파일 -> 참조하는 클래스 이름 목록     (파일을 열지 않는다)
  read_checkpoint(path)      파일 -> 체크포인트 내용 그대로         (모델 객체가 들어 있는 dict)
  extract_state_dict(ckpt)   체크포인트 내용 -> {이름: float32 텐서}
  read_state_dict(path)      위 과정을 한 번에

이 모듈은 혼자서 쓸 수 있다. torch 외에 패키지의 다른 모듈을 import 하지 않는다.
scripts/state_dict.py 로 직접 실행하면 파일 하나를 읽어 요약을 출력하거나 state_dict 로 저장한다.

파일은 항상 weights_only=True (안전 모드) 로 연다. 참조하는 클래스가 torch.nn / ultralytics.nn
범위를 벗어나면 열지 않고 중단한다.
"""

import argparse
import importlib

import torch
import torch.nn as nn

TORCH_PREFIX = "torch.nn.modules."
STUB_PREFIX = "ultralytics.nn."


def referenced_classes(path):
    """체크포인트가 참조하는 클래스 이름을 정렬해서 반환한다. 허용 범위 밖의 이름이 있으면 중단한다."""
    names = sorted(torch.serialization.get_unsafe_globals_in_checkpoint(str(path)))
    rejected = [n for n in names if not n.startswith((TORCH_PREFIX, STUB_PREFIX))]
    if rejected:
        raise RuntimeError(f"허용 범위 밖의 클래스를 참조하는 체크포인트입니다: {rejected}")
    return names


def _resolve(name):
    """클래스 이름 -> 클래스. torch 것은 진짜를, ultralytics 것은 이름만 같은 빈 클래스를 준다."""
    module_name, _, attr = name.rpartition(".")
    if name.startswith(TORCH_PREFIX):
        return getattr(importlib.import_module(module_name), attr)
    # 파라미터와 buffer 를 담는 그릇 역할만 한다.
    return type(attr, (nn.Module,), {"__module__": module_name})


def read_checkpoint(path):
    """
    체크포인트 파일의 내용을 그대로 반환한다.

    원본 YOLOE 체크포인트라면 {'model': 모델 객체, 'ema': ..., 'epoch': ..., ...} 형태이고,
    state_dict 로 저장된 파일이라면 {이름: 텐서} 이다.
    """
    classes = [_resolve(name) for name in referenced_classes(path)]
    with torch.serialization.safe_globals(classes):
        return torch.load(str(path), map_location="cpu", weights_only=True)


def _find_model(ckpt):
    """체크포인트 dict 에서 모델 객체를 고른다. 'ema' 가 있으면 그것을, 없으면 'model' 을 쓴다."""
    for key in ("ema", "model"):
        if isinstance(ckpt.get(key), nn.Module):
            return ckpt[key]
    raise RuntimeError(f"체크포인트에서 모델을 찾지 못했습니다 (키: {sorted(ckpt)})")


def extract_state_dict(ckpt):
    """read_checkpoint() 의 결과에서 {이름: float32 텐서} 를 꺼낸다."""
    is_state_dict = all(isinstance(v, torch.Tensor) for v in ckpt.values())
    state = ckpt if is_state_dict else _find_model(ckpt).state_dict()
    return {name: tensor.detach().float() for name, tensor in state.items()}


def read_state_dict(path):
    """체크포인트 파일에서 {이름: float32 텐서} 를 반환한다."""
    return extract_state_dict(read_checkpoint(path))


def main(argv=None):
    ap = argparse.ArgumentParser(description="체크포인트 파일에서 state_dict 를 읽어 요약을 출력한다.")
    ap.add_argument("path", help="체크포인트 파일 (.pt)")
    ap.add_argument("--list", action="store_true", help="모든 텐서의 이름과 크기를 출력한다")
    ap.add_argument("--classes", action="store_true", help="파일이 참조하는 클래스 이름을 출력한다")
    ap.add_argument("--save", metavar="PATH", help="state_dict 를 이 경로에 저장한다")
    args = ap.parse_args(argv)

    if args.classes:
        print("\n".join(referenced_classes(args.path)))
        return
    state = read_state_dict(args.path)
    if args.list:
        for name, tensor in state.items():
            print(name, list(tensor.shape))
    print(f"[state_dict] {args.path}: 텐서 {len(state)}개, 값 {sum(t.numel() for t in state.values()):,}개")
    if args.save:
        torch.save(state, args.save)
        print(f"[saved] {args.save}")


if __name__ == "__main__":
    main()
