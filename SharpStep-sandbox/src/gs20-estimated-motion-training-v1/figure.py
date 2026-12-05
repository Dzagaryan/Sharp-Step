"""Fixed center crops of one ordinary frame and the first transfer record."""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from study import ARCHIVE, HERE, cal, cases, networks, load_model


def main():
    net = networks()["mixed-6119"]
    old = load_model(ARCHIVE/"rapid.pt")
    with (HERE/"strength.pkl").open("rb") as f:
        reg = pickle.load(f)["mixed-6119"]
    with (ARCHIVE/"strength.pkl").open("rb") as f:
        reg_old = pickle.load(f)["rapid"]
    clean = next(r for r in cases("ordinary") if r[1:3] == ("51",75))
    noisy = next(cases("noisy"))
    fig, axes = plt.subplots(2, 4, figsize=(10,4.2), layout="constrained")
    for row, (case, noise) in enumerate(((clean,False),(noisy,True))):
        _,clip,i,img,ref,guides,base = case
        p = guides[2]
        panels = (base,cal.apply(old,reg_old,img,p,noise),cal.apply(net,reg,img,p,noise),ref)
        for col, im in enumerate(panels):
            ax = axes[row,col]
            ax.imshow(im[60:156,128:256],interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(("База", "Прежняя CNN", "Дообученная CNN", "Резкий эталон")[col])
        axes[row,0].set_ylabel("Чистый GS20" if not noise else "Шумный GS20")
        print(row,clip,i,flush=True)
    fig.savefig(HERE/"crops.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
