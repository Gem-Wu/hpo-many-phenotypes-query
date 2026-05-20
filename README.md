# HPO Disease and Gene Association Pipeline

This pipeline queries Human Phenotype Ontology (HPO) terms, retrieves their disease and gene associations from JAX ontology services, ranks the associated entities by phenotype overlap, and exports the results as CSV files.

## What It Does

The script `hpojointquery.py` starts from a configured list of HPO term IDs and performs a phenotype-based search for related diseases and genes. For each HPO term, it fetches term metadata, retrieves disease and gene annotations, normalizes the API responses into tabular records, and ranks diseases and genes by how many searched HPO terms they match.

The ranking is based primarily on `matched_hpo_count`, which counts the number of unique searched HPO terms associated with each disease or gene. Ties are sorted by total edge count and then by ID.

## Input HPO Terms

The default query terms are configured in `HPO_TERMS` inside `hpojointquery.py`:

```text
HP:0004969
HP:0001655
HP:0001263
HP:0000347
HP:0000220
HP:0001601
HP:0003316
```

Edit that list to run the same pipeline against a different phenotype set.

## Data Sources

The pipeline uses JAX ontology services:

- HPO term metadata: `https://ontology.jax.org/api/hp/terms/{hpo_id}`
- Disease and gene annotations: `https://ontology.jax.org/api/network/annotation/{hpo_id}`

HTTP requests use a persistent `requests.Session` with retries for transient failures such as rate limits and server errors.

## Pipeline Steps

1. Fetch metadata for each HPO term.
2. Fetch disease and gene annotations for each HPO term.
3. Normalize disease and gene records into pandas DataFrames.
4. Rank diseases and genes by phenotype overlap.
5. Export raw edge tables and ranked result tables to CSV.
6. Print the top 20 disease and gene matches to the console.

## Outputs

The script writes these files in the same directory:

| File | Description |
| --- | --- |
| `hpo_terms.csv` | Metadata for each queried HPO term. |
| `hpo_disease_edges.csv` | Raw normalized HPO-to-disease association rows. |
| `hpo_disease_rank.csv` | Diseases ranked by number of matched HPO terms. |
| `hpo_gene_edges.csv` | Raw normalized HPO-to-gene association rows. |
| `hpo_gene_rank.csv` | Genes ranked by number of matched HPO terms. |

The latest successful run produced:

| File | Rows |
| --- | ---: |
| `hpo_terms.csv` | 7 |
| `hpo_disease_edges.csv` | 4444 |
| `hpo_disease_rank.csv` | 3578 |
| `hpo_gene_edges.csv` | 3291 |
| `hpo_gene_rank.csv` | 2376 |

## Requirements

Install these Python packages:

```text
requests
pandas
```

On this machine, the working interpreter is Anaconda Python:

```powershell
C:\Users\equat\anaconda3\python.exe -B .\hpojointquery.py
```

The `-B` flag prevents Python from writing bytecode cache files, which avoids local `__pycache__` permission issues.

## Interpreting Results

The ranked CSV files are usually the most useful outputs:

- `hpo_disease_rank.csv` shows disease candidates sorted by overlap with the searched phenotype set.
- `hpo_gene_rank.csv` shows gene candidates sorted by overlap with the searched phenotype set.
- `matched_hpo_ids` lists which queried phenotypes contributed to each match.
- `matched_hpo_count` is the main ranking score.
- `total_edge_count` is used as a secondary tie-breaker.

For the latest run, the top disease match was `Kabuki Syndrome 1`, and the top gene match was `LTBP4`.
