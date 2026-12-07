"""Small fixes to the installed SkyPilot, applied automatically by the CLI.

RunPod: SkyPilot 0.14.x reads the pod's port mappings from RunPod's v2 REST API,
which can return ssh.direct = null and runtime.ports = null for a running pod even
though the ports are mapped. SkyPilot then waits forever at "Waiting for instances
to be ready (0/1)", and `sky status --endpoint` times out. The fix adds a fallback
that asks RunPod's GraphQL API directly for the public TCP mappings (SSH and
served ports such as 8000). It doesn't use runpod.get_pod(): in runpod SDK 2.x that
reads the same v2 endpoint.

Each patch is idempotent. Provisioning runs inside the SkyPilot API server, so
after a new patch the server is restarted (the next sky command starts it again).
"""
import importlib.util
import pathlib
import subprocess
import sys

MARK = '# thousandml: graphql ports fallback v3'
# Earlier versions of this patch; upgraded in place.
_OLD_MARKS = ('# thousandml: graphql ssh fallback', '# thousandml: graphql ports fallback v2')

_RUNPOD_OLD = """    if ssh is None and 22 in info['port2endpoint']:
        ssh = info['port2endpoint'][22]
"""
_RUNPOD_NEW = _RUNPOD_OLD + f"""    if ssh is None or not info['port2endpoint']:  {MARK}
        for _port, _endpoint in _thousandml_graphql_ports(pod['id']).items():
            info['port2endpoint'].setdefault(_port, _endpoint)
        if ssh is None and 22 in info['port2endpoint']:
            ssh = info['port2endpoint'][22]
"""
# Query GraphQL directly: runpod SDK 2.x's get_pod() reads the same v2 endpoint that
# is missing the ports, and SDK 2.x only exposes runpod.api after an explicit import.
_RUNPOD_HELPER = f'''

def _thousandml_graphql_ports(pod_id):  {MARK}
    """Public TCP port mappings from RunPod's GraphQL API: {{private: {{host, port}}}}."""
    import importlib as _importlib
    import json as _json
    out = {{}}
    try:
        _graphql = _importlib.import_module('runpod.api.graphql')
        _query = ('query {{ pod(input: {{podId: ' + _json.dumps(pod_id) + '}}) '
                  '{{ runtime {{ ports {{ ip isIpPublic privatePort publicPort type }} }} }} }}')
        _resp = _graphql.run_graphql_query(_query, api_key=runpod._get_api_key())
        _pod = ((_resp or {{}}).get('data') or {{}}).get('pod') or {{}}
        for p in (_pod.get('runtime') or {{}}).get('ports') or []:
            if (p.get('type') == 'tcp' and p.get('isIpPublic') and p.get('ip') and
                    p.get('privatePort') and p.get('publicPort')):
                out[int(p['privatePort'])] = {{'host': p['ip'], 'port': int(p['publicPort'])}}
    except Exception:  # pylint: disable=broad-except
        pass
    return out
'''

# What earlier versions inserted into _parse_pod, so they can be removed before upgrading.
_OLD_INSERTS = (
    """    if ssh is None:  # thousandml: graphql ssh fallback
        ssh = _thousandml_graphql_ssh(pod['id'])
""",
    """    if ssh is None or not info['port2endpoint']:  # thousandml: graphql ports fallback v2
        for _port, _endpoint in _thousandml_graphql_ports(pod['id']).items():
            info['port2endpoint'].setdefault(_port, _endpoint)
        if ssh is None and 22 in info['port2endpoint']:
            ssh = info['port2endpoint'][22]
""",
)


def _sky_file(rel):
    spec = importlib.util.find_spec('sky')
    if spec is None or not spec.submodule_search_locations:
        return None
    path = pathlib.Path(list(spec.submodule_search_locations)[0]) / rel
    return path if path.exists() else None


def patch_runpod_ssh():
    """Returns 'patched', 'ok' (already patched or not needed) or 'skipped'."""
    path = _sky_file('provision/runpod/utils.py')
    if path is None:
        return 'ok'                        # SkyPilot or its RunPod support not installed
    src = path.read_text()
    if MARK in src:
        return 'ok'
    if any(m in src for m in _OLD_MARKS):  # remove an earlier version of this patch
        for insert in _OLD_INSERTS:
            src = src.replace(insert, '', 1)
        cut = min((i for i in (src.find('\n\ndef _thousandml_graphql_ssh('),
                               src.find('\n\ndef _thousandml_graphql_ports(')) if i != -1),
                  default=-1)
        if cut != -1:
            src = src[:cut] + '\n'
    if _RUNPOD_OLD not in src or any(m in src for m in _OLD_MARKS):
        return 'skipped'                   # a SkyPilot version this patch does not know
    try:
        path.write_text(src.replace(_RUNPOD_OLD, _RUNPOD_NEW, 1) + _RUNPOD_HELPER)
    except OSError as e:
        print(f'warning: could not patch SkyPilot for RunPod ({e}); RunPod launches may hang at '
              f'"Waiting for instances to be ready"', file=sys.stderr)
        return 'skipped'
    return 'patched'


def ensure(verbose=False):
    """Apply all patches; restart the SkyPilot API server if anything changed."""
    status = patch_runpod_ssh()
    if status == 'patched':
        print('note: patched SkyPilot so RunPod launches find the pod SSH and service ports; restarting the SkyPilot API server',
              file=sys.stderr)
        subprocess.run(['sky', 'api', 'stop'], capture_output=True)
    elif status == 'skipped' and verbose:
        print('warning: this SkyPilot version is not one the RunPod fix was written for; '
              'if a RunPod launch hangs at "Waiting for instances to be ready", '
              'pip install "skypilot[runpod]==0.14.3"', file=sys.stderr)
    return status
