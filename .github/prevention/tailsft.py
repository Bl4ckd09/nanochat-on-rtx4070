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


def tailsft(mutant):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch

    path = 'scripts/chat_sft.py'
    tree = ast.parse(Path(path).read_text())
    loop, = [node for node in ast.walk(tree) if isinstance(node, ast.For)
             and isinstance(node.target, ast.Name) and node.target.id == 'micro_step']
    parent, = [node for node in ast.walk(tree) if isinstance(node, ast.While) and loop in node.body]
    start = parent.body.index(loop)
    # Execute the real accumulation loop and normalization, excluding the LR scheduler.
    step = compile(ast.Module(parent.body[start:start + 2], type_ignores=[]), path, 'exec')

    def gradient(size):
        w = torch.tensor(1., requires_grad=True)
        batches = [(torch.full((n, 1), factor), torch.zeros(n, 1), torch.arange(n))
                   for n, factor in [(size, 1.), (1, 3.)]]
        env = runpy.run_path('nanochat/tail_filter.py')
        if mutant:
            # Restore equal microbatch weighting. Both synthetic batches are nonempty.
            env['normalize_token_gradients'] = lambda *a: True
            original = env['tail_loss_sum']

            def means(*args, **kwargs):
                total, count, keep = original(*args, **kwargs)
                return total / count, count, keep

            env['tail_loss_sum'] = means
        env.update(args=SimpleNamespace(no_pack=True, tail_mode='margin'), micro_batches=2,
                   train_loader=iter(batches), l0=torch.zeros(size), autocast_ctx=nullcontext(),
                   model=lambda x, y, loss_reduction: w * x, tail_scores=None, tail_fraction=0.,
                   tail_generator=None, loss_totals=torch.zeros(2), log_tail=False,
                   ddp=False, ddp_world_size=1, trainable_params=[w], step=0, step_limit=1)
        exec(step, env)
        return w.grad.item()

    return dict(equal_batches=gradient(1) == 2.,
                token_weighted_gradient=math.isclose(gradient(16), 19/17, rel_tol=1e-6))


result = tailsft(mutant)
print(json.dumps(result, allow_nan=False))
