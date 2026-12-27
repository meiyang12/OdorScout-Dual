# Attribution and terms of use

The MIT license in [LICENSE](LICENSE) covers the original OdorScout Dual code and accompanying documentation. The software license does not relicense third-party data, pretrained models, or external software. The included trained parameters are provided for evaluating the reported model. No separate open license for the Dual parameters is asserted here.

## Training and evaluation sources

- The training data include records derived from **M2iOR**, v1.0.3, by Geslin et al. [Article](https://doi.org/10.1093/nar/gkag1158) · [Data releases](https://m2ior.chemsensim.fr/versions) · [Original repository](https://github.com/chemosim-lab/M2iOR) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include selection for training, sequence and structure reconciliation, response adjudication, evidence grading, grouping, and deduplication. The original authors do not endorse this derived dataset.
- Additional experimental facts were curated from primary studies. The [evidence table](data/evidence.tsv) links records to the original DOIs. Credit the original investigators when reusing individual findings. Article text, figures and supplementary archives are excluded.
- The package includes a candidate index and computed descriptors. The 4,999-compound benchmark comprises 618 compounds retained from M2iOR and 4,381 from [COCONUT](https://coconut.naturalproducts.net/download) (September 2024 release, [CC0](https://creativecommons.org/publicdomain/zero/1.0/)). The 194 additional chemical identities were curated by iORAtlas. The extended set supports the 5,193-compound application. Candidate membership does not establish experimental activity.
- Family profiles PF02949, PF08395 and PF13853 are from [Pfam](https://pfam-docs.readthedocs.io/en/latest/) (CC0). Sequence screening resources include M2iOR and [NCBI](https://www.ncbi.nlm.nih.gov/home/about/policies/) records. Reference entries for exclusion checks are separate from training observations.
- ESM-2 weights are obtained separately from the [upstream model repository](https://huggingface.co/facebook/esm2_t33_650M_UR50D). Consult the upstream model card and terms. The expected revision and digests are listed in `resources/download_manifest.json`.

The public training export contains factual observations and source references. No blanket MIT license is granted for the data compilation or for any third-party content.
