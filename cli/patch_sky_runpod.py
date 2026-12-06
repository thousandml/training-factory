"""Make SkyPilot's RunPod provisioner find the pod's SSH port.

RunPod's v2 REST API can return ssh.direct = null and runtime.ports = null for a
running pod even though port 22 is mapped. SkyPilot then waits forever
("Waiting for instances to be ready (0/1)"). This patch adds a fallback that asks
RunPod's GraphQL API (the `runpod` SDK) for the port mapping. Safe to run twice.
"""
import importlib.util, pathlib, sys

MARK = '# thousandml: graphql ssh fallback'
OLD = """    if ssh is None and 22 in info['port2endpoint']:
        ssh = info['port2endpoint'][22]
"""
NEW = OLD + f"""    if ssh is None:  {MARK}
        ssh = _thousandml_graphql_ssh(pod['id'])
"""
HELPER = f'''

def _thousandml_graphql_ssh(pod_id):  {MARK}
    try:
        import runpod as _sdk
        _sdk.api_key = runpod._get_api_key()
        rt = (_sdk.get_pod(pod_id) or {{}}).get('runtime') or {{}}
        for p in rt.get('ports') or []:
            if (p.get('privatePort') == 22 and p.get('type') == 'tcp' and
                    p.get('isIpPublic') and p.get('ip') and p.get('publicPort')):
                return {{'host': p['ip'], 'port': p['publicPort']}}
    except Exception:  # pylint: disable=broad-except
        pass
    return None
'''

path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(
    importlib.util.find_spec('sky').submodule_search_locations[0]) / 'provision/runpod/utils.py'
src = path.read_text()
if MARK in src:
    print('already patched:', path)
    sys.exit(0)
if OLD not in src:
    sys.exit(f'unexpected SkyPilot version, pattern not found in {path}')
path.write_text(src.replace(OLD, NEW, 1) + HELPER)
print('patched:', path)
