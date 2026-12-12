"""exo touch for ComfyUI: the Mac side of the iPad's Wan token split (see wan_split.py).

Link this folder into ComfyUI's custom_nodes/, e.g.
    ln -s ~/Documents/dev/exo-touch/comfyui ~/Documents/dev/ComfyUI/custom_nodes/exo-touch
"""
from comfy_api.latest import ComfyExtension, io

from .wan_split import WanIPadSplit


class ExoTouchExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [WanIPadSplit]


def comfy_entrypoint():
    return ExoTouchExtension()
