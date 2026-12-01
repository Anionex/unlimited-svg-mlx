"""Native MLX inference for Baidu Unlimited-SVG."""

__all__ = ["UnlimitedSVG"]


def __getattr__(name):
    if name == "UnlimitedSVG":
        from .model import UnlimitedSVG

        return UnlimitedSVG
    raise AttributeError(name)
