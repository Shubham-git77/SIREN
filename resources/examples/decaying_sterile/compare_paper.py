"""Side-by-side panels: HKZ paper figure (rendered from the arXiv PDF) | our reproduction.

usage: python compare_paper.py <paper.pdf> <our out dir> <dest dir>      (needs PyMuPDF)
"""
import os
import sys
import fitz
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# figure -> (page index, clip rect in PDF points [x0, y0, x1, y1], our image(s))
CROPS = {
    "fig2": (2, (55, 75, 560, 250), ["fig2_spectra_hc.png"]),
    "fig3": (4, (60, 80, 555, 250), ["fig3_model1.png"]),
    "fig4": (5, (60, 80, 300, 245), ["fig4_model2.png"]),
    "fig5": (6, (60, 80, 555, 485), ["fig5_slices.png", "fig5_slices_sbn.png"]),
    "fig6": (7, (60, 80, 555, 470), ["fig6_m4_ue.png"]),
    "fig7": (9, (305, 50, 560, 450), ["fig2_spectra_hf.png"]),
    "fig8": (10, (55, 75, 310, 255), ["fig8_hf.png"]),
}

if __name__ == "__main__":
    pdf, ours, dest = sys.argv[1:4]
    os.makedirs(dest, exist_ok=True)
    doc = fitz.open(pdf)
    for name, (pg, rect, mine) in CROPS.items():
        png = os.path.join(dest, f"paper_{name}.png")
        doc[pg].get_pixmap(dpi=200, clip=fitz.Rect(*rect)).save(png)
        ims = [mpimg.imread(png)] + [mpimg.imread(os.path.join(ours, m)) for m in mine if os.path.exists(os.path.join(ours, m))]
        fig, ax = plt.subplots(1, len(ims), figsize=(9 * len(ims), 8), gridspec_kw=dict(width_ratios=[i.shape[1] / i.shape[0] for i in ims]), squeeze=False)
        ax = ax[0]
        for a, im, t in zip(ax, ims, ["HKZ arXiv:2406.04401"] + mine):
            a.imshow(im); a.axis("off"); a.set_title(t, fontsize=14)
        fig.tight_layout(); fig.savefig(os.path.join(dest, f"compare_{name}.png"), dpi=90); plt.close(fig)
        print(os.path.join(dest, f"compare_{name}.png"))
