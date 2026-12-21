# rail.py — rent ONE community RTX 3090 on Kar's RunPod account through the official template (the raw image hangs), poll it, end it.
#   python tools/rail.py bal | up | poll <podId> | down <podId> | pods
# The key is read from ~/.runpod/config.toml and is never printed. Only the pod this script made is ever touched.
import sys, os, time, tomllib, json
import runpod
from runpod.api.graphql import run_graphql_query
cfg = tomllib.load(open(os.path.expanduser('~/.runpod/config.toml'), 'rb')); runpod.api_key = cfg.get('apikey')
def balance(): return run_graphql_query('query { myself { clientBalance currentSpendPerHr } }')['data']['myself']
cmd = sys.argv[1]
if cmd == 'bal': print(balance())
elif cmd == 'pods': print(json.dumps(run_graphql_query('query { myself { pods { id name desiredStatus costPerHr } } }')['data']['myself']['pods']))
elif cmd == 'up':
    print('balance before', balance())
    tries = [('COMMUNITY', g) for g in [os.environ.get('GPU', 'NVIDIA GeForce RTX 3090'), 'NVIDIA RTX A6000', 'NVIDIA RTX A5000', 'NVIDIA RTX A4500', 'NVIDIA RTX A4000', 'NVIDIA GeForce RTX 3080 Ti', 'NVIDIA GeForce RTX 4090']] + [('SECURE', g) for g in ['NVIDIA RTX A5000', 'NVIDIA A40', 'NVIDIA GeForce RTX 3090']]
    for cloud, gpu in tries:
        m = ('mutation { podFindAndDeployOnDemand(input:{cloudType:%s, gpuCount:1, volumeInGb:30, containerDiskInGb:30, gpuTypeId:"%s", name:"the-weave-r4", templateId:"runpod-torch-v240", startSsh:true, volumeMountPath:"/workspace"}) { id costPerHr machineId } }' % (cloud, gpu))
        try: print('created', cloud, gpu, json.dumps(run_graphql_query(m))); break
        except Exception as e: print('no', cloud, gpu, str(e)[:80])
elif cmd == 'poll':
    pid = sys.argv[2]; t0 = time.time(); r = None
    while time.time() - t0 < float(sys.argv[3] if len(sys.argv) > 3 else 180):
        try: r = run_graphql_query('query { pod(input:{podId:"%s"}) { desiredStatus runtime { uptimeInSeconds ports { ip publicPort privatePort isIpPublic } } } }' % pid)['data']['pod']
        except Exception as e: print('retry', str(e)[:60]); time.sleep(8); continue
        if r and r['runtime'] and r['runtime']['ports']: print(json.dumps(r)); sys.exit(0)
        time.sleep(8)
    print('timeout', r); sys.exit(1)
elif cmd == 'down':
    print(run_graphql_query('mutation { podTerminate(input:{podId:"%s"}) }' % sys.argv[2])); time.sleep(3); print('balance after', balance())
