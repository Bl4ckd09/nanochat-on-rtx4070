"""Guard ordinary Python socket use in the reviewed offline probes."""
import sys
import json
import ast
import math
from pathlib import Path
import runpy


def offline(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.sendmsg',
                 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('offline source probe')


sys.addaudithook(offline)
mutant = sys.argv[1] == 'mutant'


def expression(path, line):
    node, = [n for n in ast.walk(ast.parse(Path(path).read_text()))
             if isinstance(n, (ast.Assign, ast.Expr)) and n.lineno == line]
    return compile(ast.Expression(node.value), path, 'eval')


def tailsft(mutant):
    import torch
    loss_fn = runpy.run_path('nanochat/tail_filter.py')['tail_filtered_loss']
    path = 'scripts/chat_sft.py'
    tree = ast.parse(Path(path).read_text())
    call, = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == 'backward'
             and 'micro_batches' in {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}]
    backward = compile(ast.Expression(call), path, 'eval')

    def gradient(size, steps):
        w = torch.tensor(1., requires_grad=True)
        for n, factor in [(size, 1.), (1, 3.)]:
            loss, _ = loss_fn(w * torch.full((n, 1), factor), torch.zeros(n, 1), torch.zeros(n), 0)
            eval(backward, dict(loss=loss, micro_batches=steps))
        return w.grad.item()

    return dict(equal_batches=gradient(1, 1 if mutant else 2) == 2.,
                token_weighted_gradient=math.isclose(gradient(16, 2), 19/17, rel_tol=1e-6))


result = tailsft(mutant)
print(json.dumps(result, allow_nan=False))
