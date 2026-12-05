"""Select and export low-cost position regressors on whole, separate development routes."""
from pathlib import Path
import json
import numpy as np
from sklearn.neural_network import MLPRegressor
from model import prepare, inference

HERE = Path(__file__).resolve().parent


def fit_model(x, residual, kind):
    off, scale = x.mean(0), x.std(0).clip(1e-3)
    z = np.clip((x-off)/scale, -12., 12.)
    if kind.startswith("ridge"):
        alpha = float(kind.split("-")[1])
        avg = residual.mean()
        coef = np.linalg.solve(z.T@z + len(x)*alpha*np.eye(x.shape[1]), z.T@(residual-avg))
        layers = [(coef[:, None], np.array([avg]))]
    else:
        width = int(kind.split("-")[1])
        net = MLPRegressor(hidden_layer_sizes=(width,), random_state=73921, max_iter=700,
                           alpha=1., activation="tanh", learning_rate_init=.003, tol=1e-5)
        net.fit(z, residual)
        layers = list(zip(net.coefs_, net.intercepts_))
    return dict(off=off.tolist(), scale=scale.tolist(), weights=[v.tolist() for v, _ in layers],
                biases=[b.tolist() for _, b in layers])


def summarize(values):
    errors = np.minimum(32., np.abs(np.array(values))/2)
    return dict(mean=float(errors.mean(1).mean()), p95=float(np.quantile(errors,.95,axis=1).mean()),
                means=errors.mean(1).tolist(), percentiles=np.quantile(errors,.95,axis=1).tolist())


def main():
    paths = sorted((HERE/"development/hold").glob("*.npz"))
    assert len(paths)==36
    data = []
    for p in paths:
        with np.load(p) as z:
            data.append({k:z[k] for k in z.files})
    tr, va = data[:24], data[24:]
    labels = ["visual", "fit3", "fit5", "quadratic3", "quadratic5", "gyro_visual"]
    scores = {m: summarize([r["analytic"][:, i]-r["truth"] for r in va]) for i, m in enumerate(labels)}
    selection = {}
    for kind, anchor in (("visual", 0), ("gyro", 5)):
        candidates = {}
        def xy(rows):
            return (np.concatenate([r[kind] for r in rows]),
                    np.concatenate([r["truth"]-r["analytic"][:,anchor] for r in rows]))
        for name in ("ridge-0.01", "ridge-0.1", "ridge-1.0", "mlp-12", "mlp-32"):
            model = fit_model(*xy(tr), name)
            f = prepare(model)
            sc = summarize([inference(r[kind], f)+r["analytic"][:, anchor]-r["truth"] for r in va])
            scores[kind+"-"+name] = sc
            candidates[name] = sc
        ref = scores[labels[anchor]]
        use = [k for k,s in candidates.items() if s["p95"]<=ref["p95"] and s["mean"]<ref["mean"]]
        if not use:
            selection[kind] = dict(kind=kind, model=None, anchor=labels[anchor])
        else:
            chosen = min(use, key=lambda k:candidates[k]["mean"])
            selection[kind] = dict(kind=kind, model=chosen, anchor=labels[anchor],
                                   coefficients=fit_model(*xy(data), chosen))
    (HERE/"selection.json").write_text(json.dumps(selection, indent=1)+"\n")
    (HERE/"validation.json").write_text(json.dumps(scores, indent=1)+"\n")
    for k, s in scores.items():
        print(k, round(s["mean"], 4), round(s["p95"], 4))


if __name__=="__main__":
    main()
