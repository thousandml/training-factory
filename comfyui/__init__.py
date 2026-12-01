try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except ImportError as exc:  # not running inside ComfyUI, or a ComfyUI without weight adapters
    import logging
    logging.getLogger('GCMP').warning('GCMP nodes not loaded: %s (needs a recent ComfyUI)', exc)
    NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = {}, {}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
