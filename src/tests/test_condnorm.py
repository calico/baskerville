import copy

import torch

from baskerville.layers import Norm


def test_species_batch_norm_compiles():
    """batch_sp_v2 traces through inductor's decompositions (a 0-d species index broke
    index_add_ in compiled training) and matches eager in forward, backward and eval."""
    torch.manual_seed(0)
    eager = Norm("batch_sp_v2", in_dim=8, num_species=3)
    compiled = copy.deepcopy(eager)
    step = torch.compile(compiled, backend="aot_eager_decomp_partition")
    for di in (0, 2, 2):
        x0 = torch.randn(4, 8, 16, requires_grad=True)
        x1 = x0.detach().clone().requires_grad_(True)
        y0, y1 = eager(x0, di), step(x1, di)
        torch.testing.assert_close(y1, y0)
        y0.pow(2).mean().backward()
        y1.pow(2).mean().backward()
        torch.testing.assert_close(x1.grad, x0.grad)
        torch.testing.assert_close(compiled.layer.weight.grad, eager.layer.weight.grad)
        torch.testing.assert_close(compiled.layer.bias.grad, eager.layer.bias.grad)
        eager.zero_grad()
        compiled.zero_grad()
    assert compiled.layer.num_batches_tracked.tolist() == [1, 0, 2]
    torch.testing.assert_close(compiled.layer.running_mean, eager.layer.running_mean)
    torch.testing.assert_close(compiled.layer.running_var, eager.layer.running_var)

    eager.eval()
    compiled.eval()
    with torch.no_grad():
        for di in (0, 1, 2):
            x = torch.randn(2, 8, 16)
            torch.testing.assert_close(step(x, di), eager(x, di))


def test_many_species_recompile_limit_avoids_eager_fallback():
    """With recompile_limit raised above num_species, all 12 species compile without fallback."""
    torch._dynamo.reset()
    old_limit = torch._dynamo.config.recompile_limit
    try:
        num_species = 12
        torch._dynamo.config.recompile_limit = max(old_limit, 4 * num_species + 4)
        norm = Norm("batch_sp_v2", in_dim=4, num_species=num_species)
        counter = torch._dynamo.testing.CompileCounter()
        compiled_counted = torch.compile(norm, backend=counter)
        for di in range(num_species):
            x = torch.randn(2, 4, 8)
            y = compiled_counted(x, di)
            assert torch.isfinite(y).all()
        assert counter.frame_count == num_species
    finally:
        torch._dynamo.config.recompile_limit = old_limit
        torch._dynamo.reset()


def test_species_batch_norm_cumulative_momentum_none():
    """With momentum=None, CondBatchNorm1d tracks exact 1/k cumulative mean and var per species."""
    torch.manual_seed(0)
    norm = Norm("batch_sp_v2", in_dim=4, num_species=2, momentum=None)
    norm.train()
    x0_a = torch.randn(3, 4, 8) + 2.0
    x0_b = torch.randn(3, 4, 8) - 1.0
    x1 = torch.randn(3, 4, 8) + 5.0

    norm(x0_a, 0)
    norm(x0_b, 0)
    norm(x1, 1)

    assert norm.layer.num_batches_tracked.tolist() == [2, 1]
    want_mean_0 = 0.5 * (x0_a.mean([0, 2]) + x0_b.mean([0, 2]))
    want_var_0 = 0.5 * (x0_a.var([0, 2], correction=1) + x0_b.var([0, 2], correction=1))
    torch.testing.assert_close(norm.layer.running_mean[0], want_mean_0)
    torch.testing.assert_close(norm.layer.running_var[0], want_var_0)
    torch.testing.assert_close(norm.layer.running_mean[1], x1.mean([0, 2]))
    torch.testing.assert_close(norm.layer.running_var[1], x1.var([0, 2], correction=1))

    norm.eval()
    with torch.no_grad():
        for di in (0, 1):
            y = norm(torch.randn(2, 4, 8), di)
            assert torch.isfinite(y).all()
