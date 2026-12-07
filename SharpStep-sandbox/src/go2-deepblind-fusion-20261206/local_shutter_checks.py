"""Exercise optical transposes at real borders, coefficient transport across tile edges and direct-input gradients."""
import torch
from types import SimpleNamespace
from frame_adaptation import BLOCK, COUNT, average, FrameAdaptation
from local_shutter import FINE, LocalShutter, PROGRAMS, Optics, Transport, expand, fine_update, mean_adjoint


def verify():
    torch.manual_seed(6261201)
    h, w = BLOCK, 2*BLOCK
    x = torch.randn(2, 3, h, w, dtype=torch.float64)
    y = torch.randn_like(x)
    for k in (3, 9):
        torch.testing.assert_close((average(x, k)*y).sum(), (x*mean_adjoint(y, k)).sum(), atol=1e-10, rtol=0)
    motion = torch.eye(3, dtype=x.dtype).repeat(2, 2, 9, 1, 1)
    motion[:, :, :, 0, 2] = torch.linspace(-3., 3., 9)
    sensor = torch.randn(2, 10, 50)
    command = torch.randn(2, 10, 21)
    packet = (x, x.new_tensor([[0., 0.], [8., 24.]]), motion, sensor, command)
    context = SimpleNamespace(available=x.new_tensor([[1., 1., 1.], [0., 1., 1.]]))
    scales = torch.randn(2, 2, h//BLOCK, w//BLOCK, dtype=x.dtype)
    optics = Optics(packet, context, scales, scales[:, :1])
    fields = .07*torch.randn(2, COUNT*3, h, w, dtype=x.dtype)
    transport = Transport(fields, optics)
    coef = torch.randn(2, COUNT, h//FINE, w//FINE, dtype=x.dtype)
    lhs = (transport.apply(coef)*y).sum()/(3*FINE*FINE)
    rhs = (coef*transport.adjoint(y)).sum()
    torch.testing.assert_close(lhs, rhs, rtol=0, atol=1.e-12)
    target = transport.apply(coef)
    penalty = torch.full_like(coef[:, :1], 1.e-3)
    initial = torch.zeros_like(coef)
    def energy(a):
        return (transport.apply(a)-target).square().sum()/(3*FINE*FINE)+(penalty*a.square()).sum()
    solution = transport.solve(target, initial, penalty)
    if energy(solution) >= energy(initial):
        raise ValueError('Coupled solve did not reduce its objective')
    independent = fine_update(target, optics.apply(fields), initial, penalty)
    if energy(independent) <= energy(solution):
        raise ValueError('Coupled solve lost its advantage on synthetic cross-boundary movement')
    no_blur = (transport.fields*expand(coef, FINE)[:, :, None]).sum(1)
    rec = fine_update(no_blur, fields, initial, torch.full_like(penalty, 1.e-11))
    torch.testing.assert_close(rec, coef, rtol=0, atol=1.e-7)
    observed = x.float().sigmoid()
    anchor = observed.roll(2, dims=-1)
    packet = (observed, packet[1].float(), motion.float(), sensor.requires_grad_(), command.requires_grad_())
    model = FrameAdaptation('fit_observation')
    template = model.state_dict()
    count = sum(p.numel() for p in model.parameters())
    norms = {}
    for mode in PROGRAMS:
        model = LocalShutter(mode)
        model.load_state_dict(template)
        assert count == sum(p.numel() for p in model.parameters())
        torch.testing.assert_close(model(packet, anchor), anchor, rtol=0, atol=0)
        with torch.no_grad():
            model.parameters_map[-1].weight.normal_(std=.03)
        output = model(packet, anchor)
        gs, gc = torch.autograd.grad(output.square().mean(), (sensor, command))
        values = [float(gs.norm()), float(gc.norm())]
        if not all(0 < v < float('inf') for v in values):
            raise ValueError((mode, values))
        norms[mode] = values
    return dict(count=count, adjoint_error=float((lhs-rhs).abs()), synthetic_objectives=dict(
        initial=float(energy(initial)), independent=float(energy(independent)), coupled=float(energy(solution))),
        initial_rgb_identity=True, direct_input_gradients=norms)

