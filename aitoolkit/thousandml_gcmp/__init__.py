# AI Toolkit loads every package in its extensions/ folder when a job starts. Importing this one adds
# the "gcmp" network type (network: type: gcmp). It never raises: a problem here must not stop
# AI Toolkit's other jobs, and a GCMP job reports the exact error when it builds its network.
try:
    from .gcmp_aitk import patch as _patch
    _patch()
except Exception as _exc:  # pragma: no cover
    print(f'GCMP: AI Toolkit extension not active ({_exc})')

AI_TOOLKIT_EXTENSIONS = []
