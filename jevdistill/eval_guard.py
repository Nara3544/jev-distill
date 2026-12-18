"""評価専用データ・保留教材へのアクセスを拒否する共通ガード。"""
from __future__ import annotations

import os

FORBIDDEN_PATH_PARTS = ("independent-bench", "incoming", "hydrogen")


def assert_allowed_path(path: str | os.PathLike[str]) -> None:
    """禁止されたデータ領域を含むパスを拒否する。"""
    norm = os.path.normpath(os.fspath(path)).replace("\\", "/")
    parts = set(norm.split("/"))
    for bad in FORBIDDEN_PATH_PARTS:
        if bad in parts:
            raise ValueError(f"禁止されたデータ領域は使用できません: {path}")
