#!/usr/bin/env python3

# ============================================================
# PCNet 2.0 x Virtual Cell Challenge analysis
# ============================================================
#
# Outputs are saved to:
#   analysis_output/
#
# Main analyses:
#   1. Fetch PCNet 2.0 from NDEx using ndex2
#   2. Load Virtual Cell h5ad
#   3. Map dataset genes and TFs to PCNet node identifiers
#   4. Analyze expressed genes in PCNet
#   5. Analyze TF neighborhoods in PCNet
#   6. Optional perturbation-level DE enrichment of TF neighborhoods
#
# ============================================================


# ============================================================
# Config
# ============================================================

CONFIG = {
    # ----------------------------
    # Required input
    # ----------------------------
    "adata_path": "preproc.h5",

    # If your gene symbols are in adata.var["gene_name"], set this to "gene_name".
    # If None, the script uses adata.var_names.
    "adata_gene_symbol_col": None,

    # ----------------------------
    # PCNet 2.0 from NDEx
    # ----------------------------
    # Leave UUID as None: script tries to resolve the NDEx UUID from the DOI.
    # If DOI resolution fails, paste the UUID manually here.
    "pcnet20_ndex_uuid": "e9c574f4-e87a-11ee-9621-005056ae23aa",
    "pcnet20_doi_url": "https://doi.org/10.18119/N9JP5J",

    # Whether to save the fetched PCNet edge list locally.
    "save_pcnet_edges": True,

    # ----------------------------
    # TF list
    # ----------------------------
    # Leave as None to auto-download HumanTFs TF gene names.
    # Or provide a local file with one TF gene symbol per line.
    "tf_list_path": "tf_list.txt",
    "human_tfs_url": "https://humantfs.ccbr.utoronto.ca/download/v_1.01/TF_names_v_1.01.txt",

    # ----------------------------
    # Expression filtering
    # ----------------------------
    # Gene is considered expressed if nonzero in at least this fraction of cells.
    "expression_fraction_threshold": 0.01,

    # ----------------------------
    # Optional perturbation DE analysis
    # ----------------------------
    # Set perturbation_col to None to skip perturbation-level DE analysis.
    # Common names may be: "condition", "target_gene", "gene", "perturbation", "guide_target"
    "perturbation_col": "condition",

    # Control label in perturbation_col.
    # Change this to your dataset's control label.
    # Common possibilities: "control", "non-targeting", "NTC", "CTRL"
    "control_label": "control",

    # Optional cell-type stratification.
    # Set to e.g. "cell_type" if you want DE per cell type.
    # Set to None for global perturbation-vs-control.
    "cell_type_col": None,

    "min_cells_per_group": 20,
    "de_method": "wilcoxon",
    "fdr_threshold": 0.05,
    "top_n_de_genes": 200,

    # Normalize/log1p before DE.
    # Set False if your h5ad is already normalized/log-transformed.
    "normalize_for_de": True,

    # Limit DE to perturbations with at least this many cells.
    "max_perturbations": None,

    # ----------------------------
    # Output
    # ----------------------------
    "outdir": "analysis_output",

    # ----------------------------
    # Performance
    # ----------------------------
    # For very large datasets, keep this True to avoid huge dense matrices.
    "use_sparse_safe_expression_fraction": True,
}


# ============================================================
# Imports
# ============================================================

import os
import re
import json
import gzip
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import requests
import networkx as nx
import ndex2
import mygene
import scanpy as sc

from scipy import sparse
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm


# ============================================================
# Utility functions
# ============================================================

UUID_REGEX = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


def ensure_dirs(outdir):
    paths = {
        "outdir": outdir,
        "tables": os.path.join(outdir, "tables"),
        "figures": os.path.join(outdir, "figures"),
        "reference": os.path.join(outdir, "reference"),
        "pcnet": os.path.join(outdir, "pcnet"),
    }
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    return paths


def clean_symbol(x):
    if pd.isna(x):
        return None
    x = str(x).strip()
    if x == "":
        return None
    return x.upper()


def safe_str(x):
    if x is None:
        return None
    if pd.isna(x):
        return None
    return str(x).strip()


def resolve_ndex_uuid_from_doi(doi_url):
    """
    Try to resolve a DOI landing page and extract an NDEx UUID.
    If this fails, set CONFIG["pcnet20_ndex_uuid"] manually.
    """
    print(f"[INFO] Resolving PCNet 2.0 DOI: {doi_url}")

    try:
        r = requests.get(doi_url, allow_redirects=True, timeout=60)
        r.raise_for_status()

        candidate_text = r.url + "\n" + r.text[:200000]
        uuids = UUID_REGEX.findall(candidate_text)

        if len(uuids) > 0:
            uuid = uuids[0]
            print(f"[INFO] Resolved UUID from DOI/page: {uuid}")
            return uuid

    except Exception as e:
        print(f"[WARN] DOI resolution failed: {e}")

    raise RuntimeError(
        "Could not resolve PCNet 2.0 NDEx UUID automatically. "
        "Open the DOI in a browser and paste the NDEx network UUID into "
        "CONFIG['pcnet20_ndex_uuid']."
    )


def download_text_file(url, outpath):
    print(f"[INFO] Downloading: {url}")
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    with open(outpath, "wb") as f:
        f.write(r.content)
    print(f"[INFO] Saved: {outpath}")
    return outpath


# ============================================================
# PCNet fetching and parsing
# ============================================================

def fetch_pcnet20_from_ndex(uuid):
    """
    Fetch PCNet 2.0 as a NiceCXNetwork from NDEx.
    Passing None as server uses the production NDEx server in modern ndex2.
    """
    print(f"[INFO] Fetching PCNet 2.0 from NDEx UUID: {uuid}")
    nice_cx = ndex2.create_nice_cx_from_server(None, uuid=uuid)
    print("[INFO] PCNet fetch complete.")
    try:
        print(nice_cx.print_summary())
    except Exception:
        pass
    return nice_cx


def node_value_from_dict(d, keys):
    for k in keys:
        if k in d and d[k] is not None and str(d[k]).strip() != "":
            return str(d[k]).strip()
    return None


def parse_nicecx_nodes(nice_cx):
    """
    Build a node table from NiceCX.

    Typical CX node fields:
        @id / id
        n    = name
        r    = represents

    PCNet 2.0 may use NCBI Gene IDs as represents, while name may be symbol-like.
    """
    nodes = nice_cx.get_nodes()

    rows = []
    for node_id, nd in list(nodes.items()):
        node_id_str = str(node_id)

        name = node_value_from_dict(nd, ["n", "name"])
        represents = node_value_from_dict(nd, ["r", "represents"])

        rows.append(
            {
                "cx_node_id": node_id,
                "cx_node_id_str": node_id_str,
                "name": name,
                "represents": represents,
            }
        )

    node_df = pd.DataFrame(rows)

    # Select the primary PCNet key.
    # Prefer numeric "represents" because PCNet 2.0 standardized networks are often Entrez/NCBI Gene IDs.
    def is_numeric_id(x):
        return bool(re.fullmatch(r"\d+", str(x))) if x is not None else False

    rep_numeric_frac = node_df["represents"].map(is_numeric_id).mean()
    name_numeric_frac = node_df["name"].map(is_numeric_id).mean()

    if rep_numeric_frac > 0.5:
        node_df["pcnet_id"] = node_df["represents"].astype(str)
        id_type = "entrez_from_represents"
    elif name_numeric_frac > 0.5:
        node_df["pcnet_id"] = node_df["name"].astype(str)
        id_type = "entrez_from_name"
    else:
        # Fallback: use symbol-like node names.
        node_df["pcnet_id"] = node_df["name"].map(clean_symbol)
        id_type = "symbol_from_name"

    # Best-effort symbol label for output.
    # If name is not numeric, use it as a symbol-like label.
    def symbol_label(row):
        name = safe_str(row["name"])
        rep = safe_str(row["represents"])
        if name is not None and not re.fullmatch(r"\d+", name):
            return clean_symbol(name)
        if rep is not None and not re.fullmatch(r"\d+", rep):
            return clean_symbol(rep)
        return None

    node_df["symbol_like_label"] = node_df.apply(symbol_label, axis=1)

    print(f"[INFO] PCNet node identifier mode: {id_type}")
    print(f"[INFO] Parsed PCNet nodes: {len(node_df):,}")

    return node_df, id_type


def parse_nicecx_edges(nice_cx, node_df):
    """
    Convert NiceCX edges to a pandas edge table using the selected pcnet_id.
    """
    node_id_to_pcnet = dict(zip(node_df["cx_node_id"], node_df["pcnet_id"]))
    node_id_to_symbol = dict(zip(node_df["pcnet_id"], node_df["symbol_like_label"]))

    edges = nice_cx.get_edges()
    rows = []

    for edge_id, ed in tqdm(edges.items(), desc="Parsing PCNet edges"):
        s = ed.get("s", ed.get("source"))
        t = ed.get("t", ed.get("target"))

        if s not in node_id_to_pcnet or t not in node_id_to_pcnet:
            continue

        a = node_id_to_pcnet[s]
        b = node_id_to_pcnet[t]

        if a is None or b is None:
            continue

        a = str(a)
        b = str(b)

        if a == b:
            continue

        # Canonicalize undirected edge order.
        if a > b:
            a, b = b, a

        rows.append((a, b))

    edges_df = pd.DataFrame(rows, columns=["source", "target"]).drop_duplicates()

    edges_df["source_symbol"] = edges_df["source"].map(node_id_to_symbol)
    edges_df["target_symbol"] = edges_df["target"].map(node_id_to_symbol)

    print(f"[INFO] Parsed PCNet edges: {len(edges_df):,}")
    return edges_df


# ============================================================
# Gene mapping
# ============================================================

def map_symbols_to_entrez(symbols, outpath=None):
    """
    Map human gene symbols to Entrez IDs using mygene.info.
    """
    symbols = sorted(set([clean_symbol(s) for s in symbols if clean_symbol(s) is not None]))

    print(f"[INFO] Mapping {len(symbols):,} gene symbols to Entrez IDs using mygene.info")

    mg = mygene.MyGeneInfo()
    results = mg.querymany(
        symbols,
        scopes="symbol,alias,ensembl.gene",
        fields="entrezgene,symbol,name",
        species="human",
        as_dataframe=False,
        returnall=False,
        verbose=False,
    )

    rows = []
    for r in results:
        q = clean_symbol(r.get("query"))
        entrez = r.get("entrezgene", None)
        resolved_symbol = clean_symbol(r.get("symbol"))

        if entrez is None:
            rows.append(
                {
                    "query_symbol": q,
                    "entrez_id": None,
                    "resolved_symbol": resolved_symbol,
                    "notfound": bool(r.get("notfound", False)),
                }
            )
        else:
            rows.append(
                {
                    "query_symbol": q,
                    "entrez_id": str(entrez),
                    "resolved_symbol": resolved_symbol,
                    "notfound": False,
                }
            )

    df = pd.DataFrame(rows)

    # For duplicate query symbols, prefer mapped rows.
    df["has_entrez"] = df["entrez_id"].notna()
    df = (
        df.sort_values(["query_symbol", "has_entrez"], ascending=[True, False])
        .drop_duplicates("query_symbol", keep="first")
        .drop(columns=["has_entrez"])
    )

    if outpath is not None:
        df.to_csv(outpath, index=False)

    mapped = df["entrez_id"].notna().sum()
    print(f"[INFO] Mapped to Entrez: {mapped:,} / {len(df):,}")

    return df


# ============================================================
# AnnData loading and expression
# ============================================================

def load_adata_and_gene_table(config, paths):
    adata = sc.read_h5ad(config["adata_path"])
    print("[INFO] Loaded AnnData:")
    print(adata)

    if config["adata_gene_symbol_col"] is not None:
        col = config["adata_gene_symbol_col"]
        if col not in adata.var.columns:
            raise ValueError(f"adata.var does not contain column: {col}")
        raw_symbols = adata.var[col].astype(str).tolist()
    else:
        raw_symbols = adata.var_names.astype(str).tolist()

    var_df = pd.DataFrame(
        {
            "var_name": adata.var_names.astype(str),
            "gene_symbol": [clean_symbol(x) for x in raw_symbols],
        }
    )

    var_df.to_csv(os.path.join(paths["tables"], "adata_gene_table_initial.csv"), index=False)

    return adata, var_df


def compute_expression_fraction(adata):
    X = adata.X

    if sparse.issparse(X):
        expr_fraction = np.asarray((X > 0).mean(axis=0)).ravel()
    else:
        expr_fraction = np.asarray((X > 0).mean(axis=0)).ravel()

    return expr_fraction


# ============================================================
# Graph adjacency
# ============================================================

def build_adjacency_from_edges(edges_df, universe_ids=None):
    """
    Build an undirected adjacency dict.
    If universe_ids is provided, only keep edges where at least one endpoint is relevant?
    Here we keep edges where both endpoints are in universe for faster TF-neighbor expression analysis.
    """
    adj = defaultdict(set)

    if universe_ids is not None:
        universe_ids = set(universe_ids)
        use_edges = edges_df[
            edges_df["source"].isin(universe_ids) & edges_df["target"].isin(universe_ids)
        ]
    else:
        use_edges = edges_df

    for a, b in tqdm(
        use_edges[["source", "target"]].itertuples(index=False, name=None),
        total=len(use_edges),
        desc="Building adjacency",
    ):
        adj[a].add(b)
        adj[b].add(a)

    return adj


def neighbors_of(adj, node):
    return adj.get(node, set())


# ============================================================
# Coverage and TF-neighbor analysis
# ============================================================

def run_coverage_and_tf_neighbor_analysis(
    adata,
    var_df,
    pcnet_node_df,
    pcnet_edges_df,
    pcnet_id_type,
    tf_symbols,
    paths,
    config,
):
    # Expression fraction.
    expr_fraction = compute_expression_fraction(adata)
    var_df["expr_fraction"] = expr_fraction

    expressed_symbol_set = set(
        var_df.loc[
            var_df["expr_fraction"] >= config["expression_fraction_threshold"],
            "gene_symbol",
        ].dropna()
    )

    all_symbol_set = set(var_df["gene_symbol"].dropna())

    # Determine whether PCNet IDs are Entrez IDs or symbols.
    pcnet_ids = set(pcnet_node_df["pcnet_id"].dropna().astype(str))

    if pcnet_id_type.startswith("entrez"):
        # Map dataset symbols and TFs to Entrez.
        all_symbols_for_mapping = all_symbol_set | set(tf_symbols)

        map_df = map_symbols_to_entrez(
            all_symbols_for_mapping,
            outpath=os.path.join(paths["tables"], "gene_symbol_to_entrez_mapping.csv"),
        )

        symbol_to_entrez = dict(
            zip(map_df["query_symbol"], map_df["entrez_id"])
        )

        var_df["pcnet_id"] = var_df["gene_symbol"].map(symbol_to_entrez)
        tf_pcnet_ids = set(
            map_df.loc[
                map_df["query_symbol"].isin(tf_symbols) & map_df["entrez_id"].notna(),
                "entrez_id",
            ].astype(str)
        )

        pcnet_id_to_symbol = {}

        # Use mygene resolved symbol mappings where possible.
        for _, row in map_df.dropna(subset=["entrez_id"]).iterrows():
            pcnet_id_to_symbol[str(row["entrez_id"])] = row["resolved_symbol"] or row["query_symbol"]

        # Also add PCNet symbol-like labels if present.
        for _, row in pcnet_node_df.iterrows():
            pid = safe_str(row["pcnet_id"])
            sym = safe_str(row["symbol_like_label"])
            if pid is not None and sym is not None:
                pcnet_id_to_symbol[pid] = clean_symbol(sym)

    else:
        # Symbol-based PCNet.
        var_df["pcnet_id"] = var_df["gene_symbol"].map(clean_symbol)
        tf_pcnet_ids = set([clean_symbol(x) for x in tf_symbols if clean_symbol(x) is not None])
        pcnet_id_to_symbol = {pid: pid for pid in pcnet_ids}

    var_df.to_csv(os.path.join(paths["tables"], "adata_gene_table_with_pcnet_ids.csv"), index=False)

    all_dataset_pcnet_ids = set(var_df["pcnet_id"].dropna().astype(str))
    expressed_pcnet_ids = set(
        var_df.loc[
            var_df["expr_fraction"] >= config["expression_fraction_threshold"],
            "pcnet_id",
        ].dropna().astype(str)
    )

    dataset_pcnet_overlap = all_dataset_pcnet_ids & pcnet_ids
    expressed_pcnet_overlap = expressed_pcnet_ids & pcnet_ids

    tf_in_pcnet = tf_pcnet_ids & pcnet_ids
    expressed_tfs_in_pcnet = tf_pcnet_ids & expressed_pcnet_overlap

    coverage = pd.DataFrame(
        {
            "category": [
                "adata_genes_total",
                "adata_expressed_genes",
                "pcnet20_nodes",
                "pcnet20_edges",
                "adata_genes_mapped_to_pcnet_id",
                "adata_genes_present_in_pcnet20",
                "expressed_genes_present_in_pcnet20",
                "tf_list_size",
                "tf_present_in_pcnet20",
                "expressed_tf_present_in_pcnet20",
            ],
            "count": [
                len(all_symbol_set),
                len(expressed_symbol_set),
                len(pcnet_ids),
                len(pcnet_edges_df),
                len(all_dataset_pcnet_ids),
                len(dataset_pcnet_overlap),
                len(expressed_pcnet_overlap),
                len(tf_symbols),
                len(tf_in_pcnet),
                len(expressed_tfs_in_pcnet),
            ],
        }
    )

    coverage_path = os.path.join(paths["tables"], "coverage_summary.csv")
    coverage.to_csv(coverage_path, index=False)
    print("[INFO] Coverage summary:")
    print(coverage)

    # Save overlap gene lists.
    pd.DataFrame(
        {
            "pcnet_id": sorted(expressed_pcnet_overlap),
            "symbol": [pcnet_id_to_symbol.get(x, None) for x in sorted(expressed_pcnet_overlap)],
        }
    ).to_csv(os.path.join(paths["tables"], "expressed_genes_in_pcnet20.csv"), index=False)

    pd.DataFrame(
        {
            "pcnet_id": sorted(expressed_tfs_in_pcnet),
            "symbol": [pcnet_id_to_symbol.get(x, None) for x in sorted(expressed_tfs_in_pcnet)],
        }
    ).to_csv(os.path.join(paths["tables"], "expressed_tfs_in_pcnet20.csv"), index=False)

    # Build adjacency over all PCNet nodes.
    # For TF-neighbor summaries, we need neighbors of TFs even if neighbors are not expressed.
    full_adj = build_adjacency_from_edges(pcnet_edges_df, universe_ids=None)

    rows = []
    for tf_id in tqdm(sorted(tf_in_pcnet), desc="TF-neighbor summaries"):
        neigh = neighbors_of(full_adj, tf_id)
        neigh_in_dataset = neigh & dataset_pcnet_overlap
        neigh_expressed = neigh & expressed_pcnet_overlap

        rows.append(
            {
                "tf_pcnet_id": tf_id,
                "tf_symbol": pcnet_id_to_symbol.get(tf_id, None),
                "pcnet_degree": len(neigh),
                "dataset_neighbor_count": len(neigh_in_dataset),
                "expressed_neighbor_count": len(neigh_expressed),
                "fraction_neighbors_expressed": (
                    len(neigh_expressed) / len(neigh) if len(neigh) > 0 else np.nan
                ),
                "expressed_neighbor_symbols": ";".join(
                    [
                        pcnet_id_to_symbol.get(x, x)
                        for x in sorted(neigh_expressed)
                    ]
                ),
                "expressed_neighbor_pcnet_ids": ";".join(sorted(neigh_expressed)),
            }
        )

    tf_neighbor_df = pd.DataFrame(rows).sort_values(
        ["expressed_neighbor_count", "pcnet_degree"],
        ascending=False,
    )

    tf_neighbor_df.to_csv(
        os.path.join(paths["tables"], "tf_pcnet20_expressed_neighbor_summary.csv"),
        index=False,
    )

    return {
        "var_df": var_df,
        "pcnet_ids": pcnet_ids,
        "pcnet_id_to_symbol": pcnet_id_to_symbol,
        "dataset_pcnet_overlap": dataset_pcnet_overlap,
        "expressed_pcnet_overlap": expressed_pcnet_overlap,
        "tf_in_pcnet": tf_in_pcnet,
        "expressed_tfs_in_pcnet": expressed_tfs_in_pcnet,
        "full_adj": full_adj,
        "tf_neighbor_df": tf_neighbor_df,
        "coverage": coverage,
    }


# ============================================================
# DE and enrichment
# ============================================================

def prepare_de_adata(adata, config):
    if not config["normalize_for_de"]:
        return adata.copy()

    print("[INFO] Creating normalized/log1p AnnData copy for DE.")
    ad = adata.copy()
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    return ad


def compute_de_for_subset(
    adata_de,
    group_col,
    perturbation,
    control_label,
    min_cells,
    method,
    fdr_threshold,
    top_n,
):
    sub = adata_de[adata_de.obs[group_col].isin([perturbation, control_label])].copy()

    counts = sub.obs[group_col].value_counts()

    if perturbation not in counts or control_label not in counts:
        return None

    if counts[perturbation] < min_cells or counts[control_label] < min_cells:
        return None

    sc.tl.rank_genes_groups(
        sub,
        groupby=group_col,
        groups=[perturbation],
        reference=control_label,
        method=method,
        pts=False,
    )

    de = sc.get.rank_genes_groups_df(sub, group=perturbation)
    de["gene_symbol"] = de["names"].map(clean_symbol)

    de = de.dropna(subset=["pvals_adj"]).copy()
    de["abs_logfoldchanges"] = de["logfoldchanges"].abs()

    sig = de[de["pvals_adj"] <= fdr_threshold].copy()
    sig = sig.sort_values("abs_logfoldchanges", ascending=False)

    top_de_symbols = set(sig.head(top_n)["gene_symbol"].dropna())

    return top_de_symbols, de


def fisher_tf_neighborhood_enrichment(tf_id, de_ids, universe_ids, full_adj):
    universe_ids = set(universe_ids)
    de_ids = set(de_ids) & universe_ids

    tf_neighbors = neighbors_of(full_adj, tf_id) & universe_ids

    if len(de_ids) == 0 or len(tf_neighbors) == 0:
        return None

    a = len(de_ids & tf_neighbors)
    b = len(tf_neighbors - de_ids)
    c = len(de_ids - tf_neighbors)
    d = len(universe_ids - de_ids - tf_neighbors)

    if a == 0:
        # Keep zero-overlap rows? Usually not useful.
        return None

    oddsratio, pvalue = fisher_exact([[a, b], [c, d]], alternative="greater")

    return {
        "overlap_de_neighbors": a,
        "tf_neighbor_count": len(tf_neighbors),
        "de_gene_count": len(de_ids),
        "universe_size": len(universe_ids),
        "oddsratio": oddsratio,
        "pvalue": pvalue,
        "overlap_pcnet_ids": ";".join(sorted(de_ids & tf_neighbors)),
    }


def run_de_tf_enrichment(adata, analysis_state, paths, config):
    pert_col = config["perturbation_col"]
    control = config["control_label"]

    if pert_col is None:
        print("[INFO] perturbation_col is None; skipping DE enrichment.")
        return None

    if pert_col not in adata.obs.columns:
        print(f"[WARN] perturbation_col '{pert_col}' not in adata.obs; skipping DE enrichment.")
        return None

    if control not in set(adata.obs[pert_col].astype(str)):
        print(f"[WARN] control_label '{control}' not found in adata.obs['{pert_col}']; skipping DE enrichment.")
        return None

    adata_de = prepare_de_adata(adata, config)

    var_df = analysis_state["var_df"]
    symbol_to_pcnet = (
        var_df.dropna(subset=["gene_symbol", "pcnet_id"])
        .drop_duplicates("gene_symbol")
        .set_index("gene_symbol")["pcnet_id"]
        .astype(str)
        .to_dict()
    )

    pcnet_id_to_symbol = analysis_state["pcnet_id_to_symbol"]
    full_adj = analysis_state["full_adj"]
    universe_ids = analysis_state["expressed_pcnet_overlap"]
    candidate_tfs = analysis_state["tf_in_pcnet"]

    all_results = []
    de_summary_rows = []

    cell_type_col = config["cell_type_col"]

    if cell_type_col is not None and cell_type_col in adata_de.obs.columns:
        strata = sorted(adata_de.obs[cell_type_col].dropna().astype(str).unique())
    else:
        strata = [None]

    for stratum in strata:
        if stratum is not None:
            ad_sub = adata_de[adata_de.obs[cell_type_col].astype(str) == stratum].copy()
            stratum_label = stratum
        else:
            ad_sub = adata_de
            stratum_label = "all_cells"

        perturbations = sorted(
            [
                str(x)
                for x in ad_sub.obs[pert_col].dropna().astype(str).unique()
                if str(x) != str(control)
            ]
        )

        if config["max_perturbations"] is not None:
            perturbations = perturbations[: config["max_perturbations"]]

        print(f"[INFO] Running DE enrichment for stratum={stratum_label}; perturbations={len(perturbations)}")

        for pert in tqdm(perturbations, desc=f"DE/enrichment {stratum_label}"):
            out = compute_de_for_subset(
                adata_de=ad_sub,
                group_col=pert_col,
                perturbation=pert,
                control_label=control,
                min_cells=config["min_cells_per_group"],
                method=config["de_method"],
                fdr_threshold=config["fdr_threshold"],
                top_n=config["top_n_de_genes"],
            )

            if out is None:
                continue

            top_de_symbols, de_table = out
            de_ids = set(
                [
                    str(symbol_to_pcnet[s])
                    for s in top_de_symbols
                    if s in symbol_to_pcnet and pd.notna(symbol_to_pcnet[s])
                ]
            )

            de_summary_rows.append(
                {
                    "stratum": stratum_label,
                    "perturbation": pert,
                    "top_de_symbols": len(top_de_symbols),
                    "top_de_pcnet_ids": len(de_ids),
                }
            )

            # Save per-perturbation DE table.
            safe_pert = re.sub(r"[^A-Za-z0-9_.-]+", "_", pert)
            safe_stratum = re.sub(r"[^A-Za-z0-9_.-]+", "_", stratum_label)
            de_table.to_csv(
                os.path.join(paths["tables"], f"DE_{safe_stratum}_{safe_pert}_vs_control.csv"),
                index=False,
            )

            for tf_id in candidate_tfs:
                res = fisher_tf_neighborhood_enrichment(
                    tf_id=tf_id,
                    de_ids=de_ids,
                    universe_ids=universe_ids,
                    full_adj=full_adj,
                )

                if res is None:
                    continue

                res["stratum"] = stratum_label
                res["perturbation"] = pert
                res["tf_pcnet_id"] = tf_id
                res["tf_symbol"] = pcnet_id_to_symbol.get(tf_id, None)
                res["overlap_symbols"] = ";".join(
                    [
                        pcnet_id_to_symbol.get(x, x)
                        for x in res["overlap_pcnet_ids"].split(";")
                        if x != ""
                    ]
                )

                all_results.append(res)

    de_summary = pd.DataFrame(de_summary_rows)
    de_summary.to_csv(os.path.join(paths["tables"], "de_summary.csv"), index=False)

    if len(all_results) == 0:
        print("[WARN] No TF-neighborhood enrichment results generated.")
        return None

    enrich_df = pd.DataFrame(all_results)

    # Multiple testing correction within all tests.
    enrich_df["qvalue_global"] = multipletests(enrich_df["pvalue"], method="fdr_bh")[1]

    # Also correction within each stratum/perturbation.
    enrich_df["qvalue_within_perturbation"] = np.nan
    for key, idx in enrich_df.groupby(["stratum", "perturbation"]).groups.items():
        enrich_df.loc[idx, "qvalue_within_perturbation"] = multipletests(
            enrich_df.loc[idx, "pvalue"], method="fdr_bh"
        )[1]

    enrich_df = enrich_df.sort_values(
        ["qvalue_global", "qvalue_within_perturbation", "pvalue", "oddsratio"],
        ascending=[True, True, True, False],
    )

    enrich_df.to_csv(
        os.path.join(paths["tables"], "perturbation_tf_pcnet20_neighborhood_enrichment.csv"),
        index=False,
    )

    return enrich_df


# ============================================================
# Plotting
# ============================================================

def plot_coverage(coverage, paths):
    fig_path = os.path.join(paths["figures"], "coverage_summary_barplot.png")

    plot_df = coverage.copy()
    plt.figure(figsize=(10, 5))
    plt.bar(plot_df["category"], plot_df["count"])
    plt.xticks(rotation=75, ha="right")
    plt.ylabel("Count")
    plt.title("PCNet 2.0 x dataset coverage summary")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()

    print(f"[INFO] Saved: {fig_path}")


def plot_top_tf_neighbors(tf_neighbor_df, paths, n=30):
    fig_path = os.path.join(paths["figures"], "top_tfs_by_expressed_pcnet20_neighbors.png")

    if tf_neighbor_df is None or len(tf_neighbor_df) == 0:
        print("[WARN] No TF neighbor data to plot.")
        return

    top = tf_neighbor_df.head(n).copy()
    labels = top["tf_symbol"].fillna(top["tf_pcnet_id"]).astype(str)

    plt.figure(figsize=(8, max(5, 0.25 * len(top))))
    plt.barh(labels, top["expressed_neighbor_count"])
    plt.xlabel("Expressed PCNet 2.0 neighbor count")
    plt.ylabel("TF")
    plt.title(f"Top {len(top)} TFs by expressed PCNet 2.0 neighborhood")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()

    print(f"[INFO] Saved: {fig_path}")


def plot_tf_degree_scatter(tf_neighbor_df, paths):
    fig_path = os.path.join(paths["figures"], "tf_degree_vs_expressed_neighbor_count.png")

    if tf_neighbor_df is None or len(tf_neighbor_df) == 0:
        return

    plt.figure(figsize=(7, 5))
    plt.scatter(
        tf_neighbor_df["pcnet_degree"],
        tf_neighbor_df["expressed_neighbor_count"],
        alpha=0.6,
    )
    plt.xlabel("PCNet 2.0 TF degree")
    plt.ylabel("Expressed dataset-neighbor count")
    plt.title("TF PCNet degree vs expressed-neighbor count")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()

    print(f"[INFO] Saved: {fig_path}")


def plot_enrichment_heatmap(enrich_df, paths, top_tfs=30, top_perts=30):
    if enrich_df is None or len(enrich_df) == 0:
        print("[WARN] No enrichment data to plot.")
        return

    fig_path = os.path.join(paths["figures"], "tf_perturbation_enrichment_heatmap.png")

    df = enrich_df.copy()
    df["tf_label"] = df["tf_symbol"].fillna(df["tf_pcnet_id"]).astype(str)
    df["neglog10_q"] = -np.log10(df["qvalue_within_perturbation"].clip(lower=1e-300))

    top_pair_df = df.sort_values("neglog10_q", ascending=False).head(500)

    selected_tfs = top_pair_df["tf_label"].value_counts().head(top_tfs).index.tolist()
    selected_perts = top_pair_df["perturbation"].value_counts().head(top_perts).index.tolist()

    mat = (
        df[df["tf_label"].isin(selected_tfs) & df["perturbation"].isin(selected_perts)]
        .pivot_table(
            index="perturbation",
            columns="tf_label",
            values="neglog10_q",
            aggfunc="max",
            fill_value=0,
        )
    )

    if mat.shape[0] == 0 or mat.shape[1] == 0:
        print("[WARN] Enrichment heatmap matrix empty.")
        return

    plt.figure(figsize=(max(10, 0.35 * mat.shape[1]), max(6, 0.3 * mat.shape[0])))
    plt.imshow(mat.values, aspect="auto")
    plt.colorbar(label="-log10 within-perturbation q-value")
    plt.xticks(range(mat.shape[1]), mat.columns, rotation=90)
    plt.yticks(range(mat.shape[0]), mat.index)
    plt.title("TF-neighborhood enrichment across perturbations")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=220)
    plt.close()

    print(f"[INFO] Saved: {fig_path}")


def plot_top_enrichment_pairs(enrich_df, paths, n=30):
    if enrich_df is None or len(enrich_df) == 0:
        return

    fig_path = os.path.join(paths["figures"], "top_tf_perturbation_enrichment_pairs.png")

    df = enrich_df.copy().head(n)
    df["tf_label"] = df["tf_symbol"].fillna(df["tf_pcnet_id"]).astype(str)
    df["pair"] = df["perturbation"].astype(str) + " → " + df["tf_label"].astype(str)
    df["neglog10_q"] = -np.log10(df["qvalue_global"].clip(lower=1e-300))

    plt.figure(figsize=(10, max(6, 0.3 * len(df))))
    plt.barh(df["pair"], df["neglog10_q"])
    plt.xlabel("-log10 global q-value")
    plt.ylabel("Perturbation → TF")
    plt.title("Top TF-neighborhood enrichment pairs")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=220)
    plt.close()

    print(f"[INFO] Saved: {fig_path}")


# ============================================================
# Main
# ============================================================

def main():
    warnings.filterwarnings("ignore")

    paths = ensure_dirs(CONFIG["outdir"])

    with open(os.path.join(paths["outdir"], "run_config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)

    # ----------------------------  
    # Resolve/fetch PCNet 2.0
    # ----------------------------
    pcnet_uuid = CONFIG["pcnet20_ndex_uuid"]
    if pcnet_uuid is None:
        pcnet_uuid = resolve_ndex_uuid_from_doi(CONFIG["pcnet20_doi_url"])

    nice_cx = fetch_pcnet20_from_ndex(pcnet_uuid)

    pcnet_node_df, pcnet_id_type = parse_nicecx_nodes(nice_cx)
    pcnet_node_df.to_csv(
        os.path.join(paths["pcnet"], "pcnet20_nodes_parsed.csv"),
        index=False,
    )

    pcnet_edges_df = parse_nicecx_edges(nice_cx, pcnet_node_df)


    ## 2 dataframes with edges and nodes that exist
    if CONFIG["save_pcnet_edges"]:
        edge_path = os.path.join(paths["pcnet"], "pcnet20_edges_parsed.tsv.gz")
        pcnet_edges_df.to_csv(edge_path, sep="\t", index=False, compression="gzip")
        print(f"[INFO] Saved: {edge_path}")

    # Free NiceCX memory.
    del nice_cx

    # ----------------------------
    # Load TF list
    # ----------------------------
    if CONFIG["tf_list_path"] is None:
        tf_path = os.path.join(paths["reference"], "HumanTFs_TF_names_v_1.01.txt")
        if not os.path.exists(tf_path):
            download_text_file(CONFIG["human_tfs_url"], tf_path)
    else:
        tf_path = CONFIG["tf_list_path"]

    with open(tf_path, "r") as f:
        tf_symbols = sorted(
            set(
                clean_symbol(line)
                for line in f
                if clean_symbol(line) is not None
            )
        )

    pd.DataFrame({"tf_symbol": tf_symbols}).to_csv(
        os.path.join(paths["reference"], "tf_symbols_used.csv"),
        index=False,
    )

    print(f"[INFO] TF symbols loaded: {len(tf_symbols):,}")

    # ----------------------------
    # Load AnnData
    # ----------------------------
    adata, var_df = load_adata_and_gene_table(CONFIG, paths)

    # ----------------------------
    # Coverage and TF-neighbor analysis
    # ----------------------------
    analysis_state = run_coverage_and_tf_neighbor_analysis(
        adata=adata,
        var_df=var_df,
        pcnet_node_df=pcnet_node_df,
        pcnet_edges_df=pcnet_edges_df,
        pcnet_id_type=pcnet_id_type,
        tf_symbols=tf_symbols,
        paths=paths,
        config=CONFIG,
    )

    # ----------------------------
    # Plots: coverage and TF neighbors
    # ----------------------------
    plot_coverage(analysis_state["coverage"], paths)
    plot_top_tf_neighbors(analysis_state["tf_neighbor_df"], paths, n=30)
    plot_tf_degree_scatter(analysis_state["tf_neighbor_df"], paths)

    # ----------------------------
    # Optional perturbation-level enrichment
    # ----------------------------
    enrich_df = run_de_tf_enrichment(
        adata=adata,
        analysis_state=analysis_state,
        paths=paths,
        config=CONFIG,
    )

    plot_enrichment_heatmap(enrich_df, paths)
    plot_top_enrichment_pairs(enrich_df, paths)

    # ----------------------------
    # Final manifest
    # ----------------------------
    manifest = {
        "pcnet20_uuid": pcnet_uuid,
        "pcnet_id_type": pcnet_id_type,
        "output_directories": paths,
        "key_outputs": {
            "coverage_summary": os.path.join(paths["tables"], "coverage_summary.csv"),
            "expressed_genes_in_pcnet20": os.path.join(paths["tables"], "expressed_genes_in_pcnet20.csv"),
            "expressed_tfs_in_pcnet20": os.path.join(paths["tables"], "expressed_tfs_in_pcnet20.csv"),
            "tf_neighbor_summary": os.path.join(paths["tables"], "tf_pcnet20_expressed_neighbor_summary.csv"),
            "de_enrichment": os.path.join(paths["tables"], "perturbation_tf_pcnet20_neighborhood_enrichment.csv"),
            "figures": paths["figures"],
        },
    }

    with open(os.path.join(paths["outdir"], "analysis_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n[DONE] Analysis complete.")
    print(f"[DONE] Outputs saved to: {CONFIG['outdir']}")


if __name__ == "__main__":
    main()
