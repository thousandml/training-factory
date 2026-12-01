# Lets ComfyUI load this repository as a custom node pack:
#   cd ComfyUI/custom_nodes && git clone https://github.com/thousandml/training-factory
# The nodes live in comfyui/. Nothing here runs when the training scripts are used directly.
from .comfyui import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
