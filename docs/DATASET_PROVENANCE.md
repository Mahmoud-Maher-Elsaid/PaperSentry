# Dataset provenance

| Local source | Observed layout | Selected input |
|---|---|---|
| `data/archives/archive (4).zip` (541,039,768 bytes) | PubMed 200k and 20k RCT, each with original-number and @-normalized variants and parallel CSV/TXT exports | `PubMed_200k_RCT/{train/train.txt,dev.txt,test.txt}` |
| `data/archives/data.tar.gz` (3,115,079 bytes) | SciFact corpus, three official claim files, five cross-validation folds, and AppleDouble metadata | `data/{corpus,claims_train,claims_dev,claims_test}.jsonl` |

PubMed TXT starts abstracts with `###PMID`, followed by uppercase role, tab, and sentence. The SciFact corpus carries `doc_id,title,abstract,structured`. Official train and development contain `evidence` and `cited_doc_ids`. Official test contains only `id` and `claim`. Evidence sets in train and development use SUPPORT and CONTRADICT with zero-based sentence indices. The preparation step records SHA-256 for both complete archives and each selected member, validates their schemas, and records the processed split artifacts. Content and schemas identify the distributions. Archive hashes identify the local copies.

- PubMed source and paper [Kaggle mirror](https://www.kaggle.com/datasets/matthewjansen/pubmed-200k-rtc), [upstream repository](https://github.com/Franck-Dernoncourt/pubmed-rct), [Dernoncourt and Lee, 2017](https://aclanthology.org/I17-2052/).
- SciFact source and paper [upstream repository](https://github.com/allenai/scifact), [Wadden et al., 2020](https://aclanthology.org/2020.emnlp-main.609/).

| Local archive | Observed SHA-256 |
|---|---|
| archive (4).zip | 09b01dcd900f2dacb665300a158e404bdbbe038d26cdbb99e761cb1e349487a2 |
| data.tar.gz | 11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be |

The local SciFact schema check read all 5,183 corpus records and 809 train, 300 development, and 300 public test claims. The fixed grouped protocol removed 34 audit-detected train/final near-duplicates. The resulting full training and validation partitions have 619 and 156 claims and zero overlapping linked corpus documents. Training and validation share 127 and 32 linked corpus documents respectively with official development. PubMed parsing was checked on the first 250 abstracts of each selected original-number member.

SciFact's upstream license specifies CC BY 4.0 for claims and evidence annotations, ODC-By 1.0 for the S2ORC corpus, and Apache 2.0 for upstream code. PubMed RCT upstream notes that individual MEDLINE/PubMed abstracts can carry copyright restrictions. Keep every archive, extracted text, predictions containing text, and evidence export local. Cite the original papers and review rights before redistributing any derived text. [SciFact license](https://github.com/allenai/scifact/blob/master/LICENSE.md) · [PubMed RCT terms discussion](https://github.com/Franck-Dernoncourt/pubmed-rct#license)
