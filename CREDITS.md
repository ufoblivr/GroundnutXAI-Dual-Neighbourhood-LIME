# Data, figures and references

## Leaf photographs

Aishwarya Manvikar and Padmanabha Reddy (2023). [*Dataset of groundnut plant leaf images for classification and detection*, version 3](https://data.mendeley.com/datasets/22p2vcbxfk/3). Mendeley Data. [DOI 10.17632/22p2vcbxfk.3](https://doi.org/10.17632/22p2vcbxfk.3). The source lists [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The [example](examples/leaf.jpg) is the early leaf spot test photograph originally named `dr_4_7409.jpg`. It has been renamed for the demo. The study used the processed train/test split. The local companion copy contains the working split, with the file-count difference documented in the [README](README.md).

Figures 1, 2, 4, 5 and 8 adapt source photographs. Each model input was converted to RGB and resized to 224 × 224. Figure 1 adds region outlines and masks. Figure 2 shows mean-colour masking. Figures 4 and 8 highlight the tested patch on paired backgrounds. Figure 5 adds signed rankings and patch overlays. The [L0](examples/L0.png) and [L4](examples/L4.png) examples overlay the five largest fitted effects on resized copies of the same leaf. The other plots and tables summarise the project’s measurements. The source authors do not endorse these results.

The [six-photo walkthrough](six_leaf/README.md) comes from the earlier project report and notebook. Its [six original examples](six_leaf/reference/selected_leaves.csv) come from the same dataset and retain their working filenames. The report is preserved byte for byte. Its figures show resizing, colour conversion, learned feature responses, segmentation, black masking, region outlines and model scores. The [earlier experiments](results/history/) also include derived plots and masked photographs. Credit the dataset authors above when reusing these images.

## Project rights

The dataset licence applies to the source photographs. This repository assigns no separate open-source licence to project code, original artwork, derived results or model weights. Contact the project rights holders for permissions outside those already granted. Authors and affiliations are omitted. No journal acceptance or peer review is claimed.

OpenAI Codex assisted with analysis code, verification, figure preparation, drafting and packaging. The empirical results come from saved project runs. The synthetic check is for software validation only.

## Related work

- [Ribeiro, Singh and Guestrin (2016), “Why Should I Trust You?”](https://doi.org/10.1145/2939672.2939778) introduced LIME.
- [Achanta et al. (2012), SLIC Superpixels](https://doi.org/10.1109/TPAMI.2012.120) describes the segmentation algorithm.
- [Garreau and Mardaoui (2021), What Does LIME Really See in Images?](https://proceedings.mlr.press/v139/garreau21a.html) examines image LIME.
- [BayLIME](https://proceedings.mlr.press/v161/zhao21a.html), [GLIME](https://proceedings.neurips.cc/paper_files/paper/2023/hash/71ed042903ed67c7f6355e5dd0539eec-Abstract-Conference.html) and [LINEX](https://proceedings.neurips.cc/paper_files/paper/2023/hash/3df874367ce2c43891aab1ab23ae6959-Abstract-Conference.html) discuss prior information, local sampling and stability. They provide context. The main experiments compare the configurations named in [the results guide](docs/results.md).
- The classifiers draw on [MobileNetV3](https://arxiv.org/abs/1905.02244), [GoogLeNet](https://arxiv.org/abs/1409.4842), [ConvNeXt](https://arxiv.org/abs/2201.03545) and [CatBoost](https://arxiv.org/abs/1706.09516). The code uses project-specific CNN architectures.

[Full study bibliography](docs/references.md) · [Project overview](README.md)
