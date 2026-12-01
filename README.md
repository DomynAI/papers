<div align="center">

# domyn-research

**Code from Domyn's research papers, published with each paper so readers can inspect the methods, run
them on their own data, and build on them.**

Every paper gets its own folder under `research-papers/`: the code its authors release, a README that
says what the release contains and how to run it, and the paper's licence and citation.

[![Domyn](https://img.shields.io/badge/by-Domyn-1f2937)](https://www.domyn.com/)
[![Licence](https://img.shields.io/badge/licence-per%20paper-blue)](#licence)

<a href="#papers">Papers</a> •
<a href="#using-the-code">Using the code</a> •
<a href="#repository-layout">Layout</a> •
<a href="#citing">Citing</a>

</div>

## Papers

| Paper | Venue | What it is | Code |
|---|---|---|---|
| VERITY: Human-VERified Rules for Tabular Data IntegrITY | IUI '27 | A review workspace and pipeline that turn a table into candidate data-quality rules and let a person review, revise and seal them | [`research-papers/verity-iui2027`](research-papers/verity-iui2027) |

## Using the code

Every paper folder is a self-contained project with its own dependencies. Start from its README: it
says what the release contains, how to install it, and how to reproduce what the release covers.

```sh
git clone https://github.com/igeniusai/domyn-research.git
cd domyn-research/research-papers/<paper>
```

## Repository layout

```text
research-papers/
└── <paper>/          one folder per paper
    ├── README.md     what the release contains, how to run it, how to cite it
    ├── LICENSE
    └── ...           the paper's code
```

## Citing

Cite the paper, not this repository. Each paper folder has a `CITATION.cff` file and a BibTeX entry in
its README.

## Licence

Each paper folder carries its own licence; check it before reusing the code. Datasets and models keep
their own licences.
