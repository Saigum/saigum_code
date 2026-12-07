import json
from collections import Counter, defaultdict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfTransformer


def condition_to_primary_pert(condition: str) -> str:
    parts = str(condition).split("+")
    non_ctrl = [part for part in parts if part.lower() != "ctrl"]
    if not non_ctrl:
        return "ctrl"
    return non_ctrl[0]


def bucket_stats_from_threshold(intersection: np.ndarray, threshold: int) -> dict:
    n = intersection.shape[0]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    ii, jj = np.where(np.triu(intersection >= threshold, k=1))
    for a, b in zip(ii.tolist(), jj.tolist()):
        union(a, b)

    buckets = defaultdict(list)
    for idx in range(n):
        buckets[find(idx)].append(idx)
    sizes = sorted((len(v) for v in buckets.values()), reverse=True)
    return {
        "threshold": threshold,
        "num_buckets": len(sizes),
        "largest_bucket": int(max(sizes) if sizes else 0),
        "smallest_bucket": int(min(sizes) if sizes else 0),
        "median_bucket": float(np.median(sizes) if sizes else 0.0),
        "mean_bucket": float(np.mean(sizes) if sizes else 0.0),
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "analysis_outputs"
    out_dir.mkdir(exist_ok=True)

    dataset_paths = {
        "adamson": root / "datasets/adamson/adamson/perturb_processed_embeddings.h5ad",
        "dixit": root / "datasets/dixit/dixit/perturb_processed_embeddings.h5ad",
        "norman": root / "datasets/norman/norman/perturb_processed_embeddings.h5ad",
        "replogle_k562_essential": root / "datasets/replogle_k562_essential/replogle_k562_essential/perturb_processed_embeddings.h5ad",
        "replogle_rpe1_essential": root / "datasets/replogle_rpe1_essential/replogle_rpe1_essential/perturb_processed_embeddings.h5ad",
    }

    pathway_df = pd.read_csv(root / "CPDB_pathways_genes.tab", sep="\t")
    gene_to_pathways = defaultdict(set)
    for pathway_idx, raw in enumerate(pathway_df["hgnc_symbol_ids"].fillna("")):
        for gene in str(raw).split(","):
            gene = gene.strip()
            if gene and gene != "nan":
                gene_to_pathways[gene].add(pathway_idx)

    dataset_gene_sets = {}
    all_perturbed_genes = set()
    for name, path in dataset_paths.items():
        adata = ad.read_h5ad(path, backed="r")
        conditions = adata.obs["condition"].astype(str).unique().tolist()
        perts = sorted({condition_to_primary_pert(c) for c in conditions if condition_to_primary_pert(c) != "ctrl"})
        genes = set(perts)
        dataset_gene_sets[name] = genes
        all_perturbed_genes.update(genes)

    all_genes = sorted(all_perturbed_genes)
    X = np.zeros((len(all_genes), len(pathway_df)), dtype=np.float32)
    pathway_memberships = []
    for i, gene in enumerate(all_genes):
        idxs = sorted(gene_to_pathways.get(gene, set()))
        if idxs:
            X[i, idxs] = 1.0
        pathway_memberships.append(len(idxs))

    pathway_memberships = np.asarray(pathway_memberships)
    covered_mask = pathway_memberships > 0
    X_cov = X[covered_mask]
    covered_genes = [g for g, mask in zip(all_genes, covered_mask) if mask]

    intersection = X_cov @ X_cov.T
    sizes = X_cov.sum(axis=1, keepdims=True)
    union = sizes + sizes.T - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard = np.where(union > 0, intersection / union, 0.0)
    np.fill_diagonal(jaccard, 1.0)

    threshold_results = [
        bucket_stats_from_threshold(intersection, threshold)
        for threshold in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
    ]

    dist = 1.0 - jaccard
    cluster_results = []
    for k in [4, 6, 8, 12, 16, 24, 32]:
        if len(covered_genes) < k:
            continue
        labels = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(dist)
        counts = Counter(labels)
        sizes_list = sorted(counts.values(), reverse=True)
        cluster_results.append({
            "k": k,
            "largest_bucket": int(max(sizes_list)),
            "smallest_bucket": int(min(sizes_list)),
            "median_bucket": float(np.median(sizes_list)),
            "mean_bucket": float(np.mean(sizes_list)),
            "std_bucket": float(np.std(sizes_list)),
        })

    tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True).fit_transform(X_cov)
    tfidf_kmeans_results = []
    for k in [4, 6, 8, 12, 16, 24, 32, 48, 64]:
        if len(covered_genes) < k:
            continue
        labels = KMeans(n_clusters=k, random_state=0, n_init=20).fit_predict(tfidf)
        counts = Counter(labels)
        sizes_list = sorted(counts.values(), reverse=True)
        tfidf_kmeans_results.append({
            "k": k,
            "largest_bucket": int(max(sizes_list)),
            "smallest_bucket": int(min(sizes_list)),
            "median_bucket": float(np.median(sizes_list)),
            "mean_bucket": float(np.mean(sizes_list)),
            "std_bucket": float(np.std(sizes_list)),
        })

    chosen_k = 32
    chosen_labels = KMeans(n_clusters=chosen_k, random_state=0, n_init=20).fit_predict(tfidf)
    gene_to_bucket = {gene: int(label) for gene, label in zip(covered_genes, chosen_labels)}

    dataset_rows = []
    for name, genes in dataset_gene_sets.items():
        buckets = [gene_to_bucket.get(g, -1) for g in sorted(genes)]
        counts = Counter(buckets)
        real_bucket_counts = {bucket: count for bucket, count in counts.items() if bucket >= 0}
        dataset_rows.append({
            "dataset": name,
            "num_unique_pert_genes": len(genes),
            "num_genes_with_pathways": int(sum(bucket >= 0 for bucket in buckets)),
            "num_genes_without_pathways": int(sum(bucket < 0 for bucket in buckets)),
            "coverage_pct": float(100.0 * sum(bucket >= 0 for bucket in buckets) / len(genes)),
            "num_buckets_used": len(real_bucket_counts),
            "largest_bucket": int(max(real_bucket_counts.values()) if real_bucket_counts else 0),
            "median_bucket": float(np.median(list(real_bucket_counts.values())) if real_bucket_counts else 0.0),
            "bucket_distribution": {str(k): int(v) for k, v in sorted(real_bucket_counts.items())},
            "uncovered_bucket_size": int(counts.get(-1, 0)),
        })

    stats = {
        "pathway_file": str(root / "CPDB_pathways_genes.tab"),
        "num_pathways": int(len(pathway_df)),
        "num_unique_perturbed_genes_across_datasets": int(len(all_genes)),
        "num_perturbed_genes_with_pathway_hit": int(covered_mask.sum()),
        "num_perturbed_genes_without_pathway_hit": int((~covered_mask).sum()),
        "pathway_membership_per_gene": {
            "min": int(pathway_memberships.min()) if len(pathway_memberships) else 0,
            "median": float(np.median(pathway_memberships)) if len(pathway_memberships) else 0.0,
            "mean": float(np.mean(pathway_memberships)) if len(pathway_memberships) else 0.0,
            "p90": float(np.percentile(pathway_memberships, 90)) if len(pathway_memberships) else 0.0,
            "max": int(pathway_memberships.max()) if len(pathway_memberships) else 0,
        },
        "pairwise_overlap_stats": {
            "median_intersection": float(np.median(intersection[np.triu_indices_from(intersection, k=1)])) if len(covered_genes) > 1 else 0.0,
            "mean_intersection": float(np.mean(intersection[np.triu_indices_from(intersection, k=1)])) if len(covered_genes) > 1 else 0.0,
            "p90_intersection": float(np.percentile(intersection[np.triu_indices_from(intersection, k=1)], 90)) if len(covered_genes) > 1 else 0.0,
            "median_jaccard": float(np.median(jaccard[np.triu_indices_from(jaccard, k=1)])) if len(covered_genes) > 1 else 0.0,
            "mean_jaccard": float(np.mean(jaccard[np.triu_indices_from(jaccard, k=1)])) if len(covered_genes) > 1 else 0.0,
            "p90_jaccard": float(np.percentile(jaccard[np.triu_indices_from(jaccard, k=1)], 90)) if len(covered_genes) > 1 else 0.0,
        },
        "threshold_bucketing": threshold_results,
        "agglomerative_bucketing": cluster_results,
        "tfidf_kmeans_bucketing": tfidf_kmeans_results,
        "recommended_assignment": {
            "method": "tfidf_kmeans",
            "k": chosen_k,
            "reason": "raw overlap buckets are highly imbalanced; TF-IDF k-means gives substantially tighter load."
        },
        "dataset_bucket_stats": dataset_rows,
    }

    (out_dir / "pathway_bucket_stats.json").write_text(json.dumps(stats, indent=2))
    pd.DataFrame(dataset_rows).drop(columns=["bucket_distribution"]).to_csv(out_dir / "pathway_bucket_stats_by_dataset.csv", index=False)

    summary_lines = [
        "Pathway-overlap stats for perturbed genes",
        f"Pathways: {len(pathway_df)}",
        f"Unique perturbed genes across datasets: {len(all_genes)}",
        f"Genes with pathway hit: {int(covered_mask.sum())}",
        f"Genes without pathway hit: {int((~covered_mask).sum())}",
        "",
        "TF-IDF k-means candidates:",
    ]
    for row in tfidf_kmeans_results:
        summary_lines.append(
            f"  k={row['k']}: largest={row['largest_bucket']}, smallest={row['smallest_bucket']}, median={row['median_bucket']:.1f}, std={row['std_bucket']:.2f}"
        )
    summary_lines.extend([
        "",
        "Dataset bucket usage:",
    ])
    for row in dataset_rows:
        summary_lines.append(
            f"  {row['dataset']}: {row['num_genes_with_pathways']}/{row['num_unique_pert_genes']} covered ({row['coverage_pct']:.2f}%), buckets={row['num_buckets_used']}, largest bucket={row['largest_bucket']}"
        )
    summary_lines.append("")
    summary_lines.append("Recommended assignment: TF-IDF k-means with k=32")
    summary_lines.append("Reason: raw overlap-threshold components chain into giant buckets, while TF-IDF weighting suppresses ubiquitous pathways and gives a much tighter load distribution.")
    (out_dir / "pathway_bucket_stats_summary.txt").write_text("\n".join(summary_lines) + "\n")


if __name__ == "__main__":
    main()
