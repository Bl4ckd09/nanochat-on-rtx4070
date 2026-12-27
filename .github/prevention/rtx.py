"""Guard ordinary Python socket use in the reviewed offline probes."""
import sys
import json
from pathlib import Path


def offline(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.sendmsg',
                 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('offline source probe')


sys.addaudithook(offline)
mutant = sys.argv[1] == 'mutant'


def rtx(mutant):
    # Inspect executable lines only. Running the script would launch training.
    script = Path('tools/automation/chain_post_training.sh').read_text()
    if mutant:
        script = script.replace('set -euo pipefail', 'set -eu')
    lines = [s.strip() for s in script.splitlines() if not s.lstrip().startswith('#')]
    return dict(pipeline_failure_propagates='set -euo pipefail' in lines,
                no_fixed_checkout=all('~/nanochat-learn/' not in s for s in lines))


result = rtx(mutant)
print(json.dumps(result, allow_nan=False))
