"""Small fixes to the installed SkyPilot, applied automatically by the CLI.

<<<<<<< ours
RunPod: SkyPilot 0.14.x reads the pod's SSH port from RunPod's v2 REST API, which
can return ssh.direct = null and runtime.ports = null for a running pod even
though port 22 is mapped. SkyPilot then waits forever at "Waiting for instances
to be ready (0/1)". The fix adds a fallback that asks RunPod's GraphQL API (the
`runpod` SDK, installed by skypilot[runpod]) for the port mapping.
=======
RunPod: SkyPilot 0.14.x reads the pod's port mappings from RunPod's v2 REST API,
which can return ssh.direct = null and runtime.ports = null for a running pod even
though the ports are mapped. SkyPilot then waits forever at "Waiting for instances
to be ready (0/1)", and `sky status --endpoint` times out. The fix adds a fallback
that asks RunPod's GraphQL API (the `runpod` SDK, installed by skypilot[runpod])
for the public TCP mappings (SSH and served ports such as 8000).
>>>>>>> theirs

Each patch is idempotent. Provisioning runs inside the SkyPilot API server, so
after a new patch the server is restarted (the next sky command starts it again).
"""
import importlib.util
import pathlib
import subprocess
import sys

<<<<<<< ours
MARK = '# thousandml: graphql ssh fallback'
=======
MARK = '# thousandml: graphql ports fallback v2'
_OLD_MARK = '# thousandml: graphql ssh fallback'      # first version, upgraded in place
>>>>>>> theirs

_RUNPOD_OLD = """    if ssh is None and 22 in info['port2endpoint']:
        ssh = info['port2endpoint'][22]
"""
<<<<<<< ours
_RUNPOD_NEW = _RUNPOD_OLD + f"""    if ssh is None:  {MARK}
        ssh = _thousandml_graphql_ssh(pod['id'])
"""
_RUNPOD_HELPER = f'''

def _thousandml_graphql_ssh(pod_id):  {MARK}
=======
_RUNPOD_NEW = _RUNPOD_OLD + f"""    if ssh is None or not info['port2endpoint']:  {MARK}
        for _port, _endpoint in _thousandml_graphql_ports(pod['id']).items():
            info['port2endpoint'].setdefault(_port, _endpoint)
        if ssh is None and 22 in info['port2endpoint']:
            ssh = info['port2endpoint'][22]
"""
_RUNPOD_HELPER = f'''

def _thousandml_graphql_ports(pod_id):  {MARK}
    """Public TCP port mappings from RunPod's GraphQL API: {{private: {{host, port}}}}."""
    out = {{}}
>>>>>>> theirs
    try:
        import runpod as _sdk
        _sdk.api_key = runpod._get_api_key()
        rt = (_sdk.get_pod(pod_id) or {{}}).get('runtime') or {{}}
        for p in rt.get('ports') or []:
<<<<<<< ours
            if (p.get('privatePort') == 22 and p.get('type') == 'tcp' and
                    p.get('isIpPublic') and p.get('ip') and p.get('publicPort')):
                return {{'host': p['ip'], 'port': p['publicPort']}}
    except Exception:  # pylint: disable=broad-except
        pass
    return None
'''

=======
            if (p.get('type') == 'tcp' and p.get('isIpPublic') and p.get('ip') and
                    p.get('privatePort') and p.get('publicPort')):
                out[int(p['privatePort'])] = {{'host': p['ip'], 'port': int(p['publicPort'])}}
    except Exception:  # pylint: disable=broad-except
        pass
    return out
'''

# What the first version inserted, so it can be removed before upgrading.
_V1_INSERT = """    if ssh is None:  # thousandml: graphql ssh fallback
        ssh = _thousandml_graphql_ssh(pod['id'])
"""

>>>>>>> theirs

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
<<<<<<< ours
    if _RUNPOD_OLD not in src:
=======
    if _OLD_MARK in src:                   # upgrade the first version of this patch
        src = src.replace(_V1_INSERT, '', 1)
        cut = src.find('\n\ndef _thousandml_graphql_ssh(')
        if cut != -1:
            src = src[:cut] + '\n'
    if _RUNPOD_OLD not in src or _OLD_MARK in src:
>>>>>>> theirs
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
<<<<<<< ours
        print('note: patched SkyPilot so RunPod launches find the pod SSH port; restarting the SkyPilot API server',
=======
        print('note: patched SkyPilot so RunPod launches find the pod SSH and service ports; restarting the SkyPilot API server',
>>>>>>> theirs
              file=sys.stderr)
        subprocess.run(['sky', 'api', 'stop'], capture_output=True)
    elif status == 'skipped' and verbose:
        print('warning: this SkyPilot version is not one the RunPod fix was written for; '
              'if a RunPod launch hangs at "Waiting for instances to be ready", '
              'pip install "skypilot[runpod]==0.14.3"', file=sys.stderr)
    return status
