from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple


_DONE = False


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _find_font_file() -> Path:
    font_path = _repo_root() / "fonts" / "gill-sans" / "GillSans.ttc"
    if not font_path.exists():
        raise FileNotFoundError(
            "Gill Sans font file not found. Expected: "
            f"{font_path} (repo should include fonts/gill-sans/GillSans.ttc)"
        )
    return font_path


def enforce_gill_sans(*, verbose: bool = False) -> Tuple[str, str]:

    global _DONE
    if _DONE:
        from matplotlib import font_manager

        family_name = "Gill Sans"
        matched = font_manager.findfont(
            font_manager.FontProperties(family=[family_name]),
            fallback_to_default=False,
        )
        return family_name, matched

    import matplotlib
    from matplotlib import font_manager

    font_path = _find_font_file()

    font_dir = font_path.parent
    try:
        font_manager.fontManager.addfont(str(font_path))
        semibold_path = font_dir / "GillSans-SemiBold.ttf"
        if semibold_path.exists():
            font_manager.fontManager.addfont(str(semibold_path))
            if verbose:
                print(f"[font] added SemiBold from {semibold_path}")
    except Exception as exc:
        if verbose:
            print(f"[font] addfont failed: {exc}")

    family_name = font_manager.FontProperties(fname=str(font_path)).get_name()

    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = [family_name]

    matched = font_manager.findfont(
        font_manager.FontProperties(family=[family_name]),
        fallback_to_default=False,
    )

    if verbose:
        print(f"[font] enforced family={family_name} matched={matched}")

    _DONE = True
    return family_name, matched
