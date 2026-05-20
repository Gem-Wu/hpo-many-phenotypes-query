import time
import logging
import requests
import pandas as pd
from typing import Dict, List, Any, Optional
from functools import wraps
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

# Configure logging with timestamps and level indicators
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)-8s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION SECTION
# ============================================================================

# HPO Terms to query
HPO_TERMS = [
    "HP:0004969",
    "HP:0001655",
    "HP:0001263",
    "HP:0000347",
    "HP:0000220",
    "HP:0001601",
    "HP:0003316",
]

# API Configuration
BASE = "https://ontology.jax.org/api/hp"
ANNOTATION_BASE = "https://ontology.jax.org/api/network"
API_TIMEOUT = 30  # seconds
SLEEP_TIME = 0.2  # seconds between requests (rate limiting)

# Retry Strategy Configuration
# Based on best practices: https://github.com/TheJacksonLaboratory/ontology-service
MAX_RETRIES = 3
RETRY_BACKOFF_FACTOR = 2  # exponential backoff: 2^n seconds
RETRY_STATUS_CODES = [429, 500, 502, 503, 504]  # retryable HTTP status codes

# Output Configuration
OUTPUT_FILES = {
    "terms": "hpo_terms.csv",
    "disease_edges": "hpo_disease_edges.csv",
    "disease_rank": "hpo_disease_rank.csv",
    "gene_edges": "hpo_gene_edges.csv",
    "gene_rank": "hpo_gene_rank.csv",
}

annotation_cache: Dict[str, Dict[str, Any]] = {}




# ============================================================================
# HTTP SESSION WITH RETRY STRATEGY
# ============================================================================

def create_session_with_retries() -> requests.Session:
    """
    Create HTTP session with resilient retry strategy and connection pooling.
    
    Based on best practices from:
    https://github.com/TheJacksonLaboratory/ontology-service
    https://docs.python-requests.org/en/latest/
    
    Returns:
        requests.Session: Configured session with retry strategy and connection pooling
    """
    session = requests.Session()
    
    # Configure retry strategy with exponential backoff
    # Retries on connection errors and specific HTTP status codes
    retry_strategy = Retry(
        total=MAX_RETRIES,
        backoff_factor=RETRY_BACKOFF_FACTOR,
        status_forcelist=RETRY_STATUS_CODES,
        allowed_methods=["GET"],  # Only retry idempotent operations
    )
    
    # Mount adapter with retry strategy to both HTTP and HTTPS
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    logger.debug(f"Created HTTP session with retry strategy: max_retries={MAX_RETRIES}, "
                 f"backoff_factor={RETRY_BACKOFF_FACTOR}, status_codes={RETRY_STATUS_CODES}")
    return session


# Create persistent session for all API requests
api_session = create_session_with_retries()


def get_json(url: str, sleep: float = SLEEP_TIME) -> Dict[str, Any]:
    """
    Fetch and parse JSON from HPO API with built-in retry logic.
    
    Args:
        url: API endpoint URL
        sleep: Seconds to sleep after successful request (rate limiting, default 0.2s)
    
    Returns:
        Parsed JSON response as dictionary
    
    Raises:
        requests.exceptions.RequestException: If request fails after all retries
        ValueError: If response is not valid JSON
    
    Note:
        Uses persistent session with automatic retry strategy on:
        - Connection errors
        - HTTP 429 (Too Many Requests)
        - HTTP 5xx (Server Errors)
    """
    try:
        logger.debug(f"Making request to {url}")
        response = api_session.get(url, timeout=API_TIMEOUT)
        response.raise_for_status()
        
        # Rate limiting: sleep between requests to be respectful to the API
        time.sleep(sleep)
        
        data = response.json()
        logger.debug(f"Successfully retrieved JSON from {url}")
        return data
        
    except requests.exceptions.Timeout as e:
        logger.error(f"Request timeout (>{API_TIMEOUT}s) for {url}")
        raise
    except requests.exceptions.HTTPError as e:
        logger.error(f"HTTP error {response.status_code} for {url}: {response.reason}")
        raise
    except requests.exceptions.ConnectionError as e:
        logger.error(f"Connection error for {url}: {str(e)}")
        raise
    except ValueError as e:
        logger.error(f"Invalid JSON response from {url}: {str(e)}")
        raise


def validate_response_structure(response: Dict[str, Any], 
                                required_keys: List[str], 
                                endpoint: str) -> bool:
    """
    Validate that API response contains expected structure.
    
    Provides early validation to catch API response format changes
    or incomplete data retrieval.
    
    Args:
        response: API response dictionary
        required_keys: List of keys that should exist in response
        endpoint: Endpoint name for logging/debugging
    
    Returns:
        True if valid, False otherwise
    
    Example:
        >>> response = {"diseases": [], "term": {...}}
        >>> validate_response_structure(response, ["diseases", "term"], "/diseases")
        True
    """
    if not isinstance(response, dict):
        logger.warning(f"{endpoint} returned non-dict response: {type(response).__name__}")
        return False
    
    missing_keys = [k for k in required_keys if k not in response]
    if missing_keys:
        logger.warning(f"{endpoint} response missing keys: {missing_keys}. "
                       f"Available keys: {list(response.keys())}")
        return False
    
    logger.debug(f"{endpoint} response validated successfully")
    return True




def get_term_metadata(hpo_id: str) -> Dict[str, Any]:
    """
    Retrieve HPO term metadata.
    
    Fetches comprehensive metadata for a specific HPO term including
    name, definition, synonyms, and other term properties.
    
    Args:
        hpo_id: HPO term identifier (e.g., 'HP:0004969')
    
    Returns:
        Parsed metadata response as dictionary
    
    Raises:
        requests.exceptions.RequestException: If API request fails
    """
    url = f"{BASE}/terms/{hpo_id}"
    try:
        response = get_json(url)
        logger.info(f"✓ Retrieved metadata for {hpo_id}")
        return response
    except Exception as e:
        logger.error(f"Failed to retrieve metadata for {hpo_id}: {str(e)}")
        raise


def get_term_annotations(hpo_id: str) -> Dict[str, Any]:
    """
    Retrieve all annotation categories for one HPO term.

    The current JAX API returns disease and gene associations together from
    the annotation network endpoint, so cache the response to avoid duplicate
    network calls when the main pipeline asks for diseases and genes.
    """
    if hpo_id in annotation_cache:
        return annotation_cache[hpo_id]

    url = f"{ANNOTATION_BASE}/annotation/{hpo_id}"
    try:
        response = get_json(url)
        annotation_cache[hpo_id] = response
        return response
    except Exception as e:
        logger.error(f"Failed to retrieve annotations for {hpo_id}: {str(e)}")
        raise


def get_term_diseases(hpo_id: str) -> Dict[str, Any]:
    """
    Retrieve disease associations for one HPO term.
    
    Fetches all diseases associated with this phenotype (HP term).
    This includes both direct and inferred disease associations.
    
    Args:
        hpo_id: HPO term identifier (e.g., 'HP:0004969')
    
    Returns:
        Parsed diseases response as dictionary
    
    Raises:
        requests.exceptions.RequestException: If API request fails
    
    Note:
        The HPO API returns all associations in a single request.
        Large phenotypes may have hundreds or thousands of associations.
        Response size handled by pandas DataFrame.
    """
    try:
        response = get_term_annotations(hpo_id)
        disease_count = len(response.get("diseases", []))
        logger.info(f"✓ Retrieved {disease_count} disease associations for {hpo_id}")
        return response
    except Exception as e:
        logger.error(f"Failed to retrieve diseases for {hpo_id}: {str(e)}")
        raise


def get_term_genes(hpo_id: str) -> Dict[str, Any]:
    """
    Retrieve gene associations for one HPO term [Inferred].
    
    Fetches all genes associated with this phenotype (HP term).
    Associations are marked as [Inferred] if derived through disease links.
    
    Args:
        hpo_id: HPO term identifier (e.g., 'HP:0004969')
    
    Returns:
        Parsed genes response as dictionary
    
    Raises:
        requests.exceptions.RequestException: If API request fails
    
    Note:
        The HPO API returns all gene associations in a single request.
        Response size handled by pandas DataFrame.
    """
    try:
        response = get_term_annotations(hpo_id)
        gene_count = len(response.get("genes", []))
        logger.info(f"✓ Retrieved {gene_count} gene associations for {hpo_id}")
        return response
    except Exception as e:
        logger.error(f"Failed to retrieve genes for {hpo_id}: {str(e)}")
        raise




def as_list(payload: Any, preferred_keys: List[str]) -> List[Any]:
    """
    Extract list from nested HPO API JSON response.
    
    The HPO API can return data in various nested structures.
    This function tries to extract a list of items using preferred
    key names first, then falls back to finding any list value.
    
    Args:
        payload: API response (could be list, dict, or other type)
        preferred_keys: Keys to check first in preferred order
    
    Returns:
        List of items, or empty list if no list found
    
    Examples:
        >>> as_list({"diseases": [...]}, ["diseases"])
        [...]
        
        >>> as_list([...], ["diseases"])
        [...]
    """
    # Direct list response
    if isinstance(payload, list):
        logger.debug(f"Payload is already a list with {len(payload)} items")
        return payload

    # Dictionary response - search for list
    if isinstance(payload, dict):
        # Try preferred keys first (most likely to contain the data)
        for key in preferred_keys:
            if key in payload and isinstance(payload[key], list):
                logger.debug(f"Found list at preferred key '{key}' with {len(payload[key])} items")
                return payload[key]

        # Fallback: find first list value (for unexpected response formats)
        for key, value in payload.items():
            if isinstance(value, list):
                logger.warning(f"Using fallback: extracted list from key '{key}' "
                               f"(not in preferred keys: {preferred_keys}). "
                               f"This may indicate API response format changed.")
                return value

    # Could not extract list
    logger.warning(f"Could not extract list from payload type {type(payload).__name__}. "
                   f"Expected one of preferred keys {preferred_keys}. Returning empty list.")
    return []


def first_present(d: Dict[str, Any], keys: List[str], 
                 default: Optional[Any] = None, 
                 field_name: str = None) -> Optional[Any]:
    """
    Extract first available value from a dictionary using possible field names.
    
    Handles API response inconsistencies by trying multiple possible
    field names and returning the first non-empty value found.
    Logs warnings when fields can't be extracted for debugging.
    
    Args:
        d: Dictionary to search
        keys: List of key names to try in order
        default: Value to return if no key found (default: None)
        field_name: Name of field being extracted (for logging)
    
    Returns:
        First non-empty value found, or default if none found
    
    Examples:
        >>> d = {"disease_id": "OMIM:123456"}
        >>> first_present(d, ["diseaseId", "disease_id", "id"])
        'OMIM:123456'
        
        >>> d = {"x": None, "y": ""}
        >>> first_present(d, ["x", "y", "z"], default="unknown")
        'unknown'
    """
    if not isinstance(d, dict):
        if field_name:
            logger.debug(f"Cannot extract {field_name}: input is not a dict (type: {type(d).__name__})")
        return default

    # Try each key in order
    for k in keys:
        if k in d and d[k] not in [None, ""]:
            logger.debug(f"Extracted {field_name or 'value'} from key '{k}'")
            return d[k]

    # No key found
    if field_name:
        logger.debug(f"Could not find {field_name} using keys {keys}. Using default: {default}")
    return default




def normalize_disease_record(hpo_id: str, hpo_label: str, disease: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize one disease association row to standard format.
    
    Extracts and normalizes disease ID, name, and source from various
    possible API response formats. Handles inconsistent field naming.
    
    Args:
        hpo_id: HPO term identifier (e.g., 'HP:0004969')
        hpo_label: HPO term label/name
        disease: Raw disease association object from API
    
    Returns:
        Normalized disease record with standard field names:
        - hpo_id: HPO term ID (e.g., 'HP:0004969')
        - hpo_label: HPO term name (e.g., 'Abnormality of hormone-mediated signaling')
        - disease_id: Disease ID (e.g., 'OMIM:613177')
        - disease_name: Disease name (e.g., 'Noonan syndrome')
        - source: Data source (e.g., 'OMIM', 'ORPHA')
        - raw: Complete raw record (for debugging)
    """
    disease_id = first_present(
        disease,
        ["diseaseId", "disease_id", "id", "databaseId", "db", "identifier"],
        field_name="disease_id"
    )

    disease_name = first_present(
        disease,
        ["diseaseName", "disease_name", "name", "label", "disease"],
        field_name="disease_name"
    )

    source = first_present(
        disease,
        ["source", "db", "database", "dataSource"],
        field_name="source"
    )
    if not source and disease_id:
        source = str(disease_id).split(":", 1)[0]

    record = {
        "hpo_id": hpo_id,
        "hpo_label": hpo_label,
        "disease_id": disease_id,
        "disease_name": disease_name,
        "source": source,
        "raw": disease,
    }
    
    if disease_id:
        logger.debug(f"Normalized disease record: {disease_id}")
    else:
        logger.warning(f"Disease record has no ID: {disease_name or 'unknown'}")
    
    return record


def normalize_gene_record(hpo_id: str, hpo_label: str, gene: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize one gene association row to standard format.
    
    Extracts and normalizes gene ID, symbol, name, and association type
    from various possible API response formats. Ensures gene IDs are
    prefixed with 'NCBIGene:' for consistency.
    
    Args:
        hpo_id: HPO term identifier (e.g., 'HP:0004969')
        hpo_label: HPO term label/name
        gene: Raw gene association object from API
    
    Returns:
        Normalized gene record with standard field names:
        - hpo_id: HPO term ID (e.g., 'HP:0004969')
        - hpo_label: HPO term name
        - gene_id: Gene ID with NCBIGene prefix (e.g., 'NCBIGene:8425')
        - entrez_id: Raw Entrez/NCBI Gene ID number
        - gene_symbol: Gene symbol (e.g., 'NRAS')
        - gene_name: Full gene name
        - association_type: Type of association (e.g., 'Inferred')
        - raw: Complete raw record (for debugging)
    """
    entrez_id = first_present(
        gene,
        ["entrezGeneId", "entrez_id", "entrezId", "id", "geneId", "ncbiGeneId"],
        field_name="entrez_id"
    )

    gene_symbol = first_present(
        gene,
        ["geneSymbol", "symbol", "gene_symbol", "name"],
        field_name="gene_symbol"
    )

    gene_name = first_present(
        gene,
        ["geneName", "gene_name", "description", "label", "name"],
        field_name="gene_name"
    )

    association_type = first_present(
        gene,
        ["associationType", "type", "evidence", "category"],
        field_name="association_type"
    )

    # Ensure gene_id has NCBIGene prefix
    if entrez_id and not str(entrez_id).startswith("NCBIGene:"):
        gene_id = f"NCBIGene:{entrez_id}"
    else:
        gene_id = entrez_id

    record = {
        "hpo_id": hpo_id,
        "hpo_label": hpo_label,
        "gene_id": gene_id,
        "entrez_id": entrez_id,
        "gene_symbol": gene_symbol,
        "gene_name": gene_name,
        "association_type": association_type,
        "raw": gene,
    }
    
    if gene_id:
        logger.debug(f"Normalized gene record: {gene_id} ({gene_symbol or 'unknown'})")
    else:
        logger.warning(f"Gene record has no ID: {gene_symbol or 'unknown'}")

    return record



def rank_associations(edge_df: pd.DataFrame, id_col: str, name_cols: List[str]) -> pd.DataFrame:
    """
    Rank diseases or genes by number of matched HPO phenotypes.
    
    Groups edge data by disease/gene ID and counts how many of the searched
    HPO terms are associated with each entity. Ranks by match count descending.
    
    This is the core ranking algorithm:
    1. Filter out records with missing ID values
    2. Group by ID (disease or gene)
    3. Count unique HPO terms for each group
    4. Aggregate HPO IDs and labels
    5. Sort by match count (descending), then by total edge count (descending)
    
    Args:
        edge_df: DataFrame with hpo_id, hpo_label, and association data
        id_col: Column name for disease/gene ID (e.g., 'disease_id', 'gene_id')
        name_cols: List of name/metadata columns to aggregate (e.g., ['disease_name', 'source'])
    
    Returns:
        Ranked DataFrame sorted by:
        1. matched_hpo_count (descending) - primary ranking criterion
        2. total_edge_count (descending) - tiebreaker
        3. id_col (ascending) - alphabetical tiebreaker
        
    Columns in output:
        - {id_col}: Disease/Gene ID (e.g., 'OMIM:613177')
        - matched_hpo_count: Number of searched HPO terms associated with this entity
        - matched_hpo_ids: Semicolon-separated list of matching HPO IDs
        - matched_hpo_labels: Semicolon-separated list of matching HPO labels
        - total_edge_count: Total number of associations (including duplicates)
        - [name_cols]: Additional metadata columns (disease_name, gene_symbol, etc.)
    
    Example:
        >>> disease_rank = rank_associations(disease_edges_df, 'disease_id', 
        ...                                  ['disease_name', 'source'])
        >>> # Top result: disease associated with 5 of 7 searched phenotypes
        >>> disease_rank.iloc[0]['matched_hpo_count']
        5
    
    Note:
        Records with missing ID values are filtered out with warning.
        Row counts are logged at INFO level for verification.
    """
    output_columns = [
        id_col,
        "matched_hpo_count",
        "matched_hpo_ids",
        "matched_hpo_labels",
        "total_edge_count",
        *name_cols,
    ]

    if edge_df.empty:
        logger.warning(f"Empty edge dataframe provided to rank_associations for {id_col}")
        return pd.DataFrame(columns=output_columns)

    initial_count = len(edge_df)
    logger.info(f"Ranking associations: {initial_count} total edges for {id_col}")
    
    # Filter out records with missing IDs
    usable = edge_df.dropna(subset=[id_col]).copy()
    filtered_count = initial_count - len(usable)
    
    if filtered_count > 0:
        logger.warning(f"Dropped {filtered_count} records ({100*filtered_count/initial_count:.1f}%) "
                       f"with missing {id_col} value")

    if usable.empty:
        logger.warning(f"No usable records found after filtering missing {id_col} values")
        return pd.DataFrame(columns=output_columns)

    # Group by ID and aggregate
    rank = (
        usable
        .groupby(id_col, dropna=False)
        .agg(
            matched_hpo_count=("hpo_id", "nunique"),  # Number of unique HPO terms
            matched_hpo_ids=("hpo_id", lambda x: ";".join(sorted(set(map(str, x))))),
            matched_hpo_labels=("hpo_label", lambda x: ";".join(sorted(set(map(str, x))))),
            total_edge_count=("hpo_id", "size"),  # Total associations (including duplicates)
        )
        .reset_index()
    )

    # Merge in metadata columns (disease_name, gene_symbol, etc.)
    for col in name_cols:
        if col in usable.columns:
            names = (
                usable
                .dropna(subset=[col])
                .groupby(id_col)[col]
                .agg(lambda x: sorted(set(map(str, x)))[0])  # Take first unique value
                .reset_index()
            )
            rank = rank.merge(names, on=id_col, how="left")
            logger.debug(f"Merged metadata column '{col}'")

    # Sort by ranking criteria
    rank = rank.sort_values(
        by=["matched_hpo_count", "total_edge_count", id_col],
        ascending=[False, False, True],
    )

    unique_count = len(rank)
    logger.info(f"Ranked {unique_count} unique {id_col} values "
                f"(range: {rank['matched_hpo_count'].min()}-{rank['matched_hpo_count'].max()} "
                f"matched phenotypes)")
    
    return rank


def main() -> None:
    """
    Main pipeline: fetch HPO phenotypes, retrieve and rank disease/gene associations.
    
    Orchestrates the complete phenotype-disease-genotype analysis pipeline:
    
    STEP 1: Fetch phenotype metadata and associations
        - Retrieves metadata for each HPO term
        - Fetches all disease associations for each term
        - Fetches all gene associations for each term
    
    STEP 2: Create normalized DataFrames
        - Normalizes disease records to standard format
        - Normalizes gene records to standard format
    
    STEP 3: Rank associations by phenotype overlap
        - Ranks diseases by number of matched HPO terms
        - Ranks genes by number of matched HPO terms
        - Sorts by match count, then edge count
    
    STEP 4: Export results
        - Saves HPO terms to CSV
        - Saves disease/gene edges (raw associations) to CSV
        - Saves ranked disease/gene results to CSV
    
    STEP 5: Report summary
        - Prints top matches to console
        - Logs execution statistics
    
    Raises:
        Exception: Re-raises any uncaught exceptions after logging
    """
    logger.info("=" * 80)
    logger.info("HPO PHENOTYPE-DISEASE-GENOTYPE PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Processing {len(HPO_TERMS)} HPO terms: {', '.join(HPO_TERMS)}")
    logger.info("=" * 80)
    
    # ========================================================================
    # STEP 1: Fetch phenotype metadata and associations
    # ========================================================================
    logger.info("\nSTEP 1: Fetching phenotype metadata and associations")
    logger.info("-" * 80)
    
    term_rows: List[Dict[str, Any]] = []
    disease_edges: List[Dict[str, Any]] = []
    gene_edges: List[Dict[str, Any]] = []
    
    failed_terms = []
    
    for idx, hpo_id in enumerate(HPO_TERMS, 1):
        try:
            logger.info(f"[{idx}/{len(HPO_TERMS)}] Processing {hpo_id}...")
            
            # Fetch term metadata
            term_meta = get_term_metadata(hpo_id)
            hpo_label = first_present(
                term_meta,
                ["name", "label", "term", "hpoName"],
                default=hpo_id,
                field_name="hpo_label"
            )

            term_rows.append({
                "hpo_id": hpo_id,
                "hpo_label": hpo_label,
                "raw": term_meta,
            })

            # Fetch disease associations
            disease_payload = get_term_diseases(hpo_id)
            diseases = as_list(disease_payload, ["diseases", "disease"])
            
            for disease in diseases:
                disease_edges.append(
                    normalize_disease_record(hpo_id, hpo_label, disease)
                )
            logger.info(f"  → Fetched {len(diseases)} disease associations")

            # Fetch gene associations
            gene_payload = get_term_genes(hpo_id)
            genes = as_list(gene_payload, ["genes", "gene"])
            
            for gene in genes:
                gene_edges.append(
                    normalize_gene_record(hpo_id, hpo_label, gene)
                )
            logger.info(f"  → Fetched {len(genes)} gene associations")
            
        except Exception as e:
            logger.error(f"✗ Failed to process {hpo_id}: {str(e)}")
            failed_terms.append((hpo_id, str(e)))
            continue
    
    logger.info("-" * 80)
    logger.info(f"STEP 1 Summary:")
    logger.info(f"  - Processed: {len(term_rows)}/{len(HPO_TERMS)} phenotypes")
    logger.info(f"  - Failed: {len(failed_terms)} terms")
    logger.info(f"  - Total disease edges collected: {len(disease_edges)}")
    logger.info(f"  - Total gene edges collected: {len(gene_edges)}")
    
    if failed_terms:
        logger.warning(f"Failed terms: {[t[0] for t in failed_terms]}")
    
    # ========================================================================
    # STEP 2: Create DataFrames
    # ========================================================================
    logger.info("\nSTEP 2: Creating DataFrames")
    logger.info("-" * 80)
    
    term_df = pd.DataFrame(term_rows)
    disease_edges_df = pd.DataFrame(disease_edges)
    gene_edges_df = pd.DataFrame(gene_edges)
    
    logger.info(f"  - HPO terms DataFrame: {len(term_df)} rows")
    logger.info(f"  - Disease edges DataFrame: {len(disease_edges_df)} rows")
    logger.info(f"  - Gene edges DataFrame: {len(gene_edges_df)} rows")

    # ========================================================================
    # STEP 3: Rank associations by phenotype overlap
    # ========================================================================
    logger.info("\nSTEP 3: Ranking disease and gene associations")
    logger.info("-" * 80)
    
    disease_rank_df = rank_associations(
        disease_edges_df,
        id_col="disease_id",
        name_cols=["disease_name", "source"],
    )
    
    gene_rank_df = rank_associations(
        gene_edges_df,
        id_col="gene_id",
        name_cols=["gene_symbol", "gene_name", "association_type"],
    )

    # ========================================================================
    # STEP 4: Export results to CSV
    # ========================================================================
    logger.info("\nSTEP 4: Exporting results to CSV files")
    logger.info("-" * 80)
    
    try:
        term_df.to_csv(OUTPUT_FILES["terms"], index=False)
        logger.info(f"  ✓ {OUTPUT_FILES['terms']} ({len(term_df)} rows)")
        
        disease_edges_df.to_csv(OUTPUT_FILES["disease_edges"], index=False)
        logger.info(f"  ✓ {OUTPUT_FILES['disease_edges']} ({len(disease_edges_df)} rows)")
        
        disease_rank_df.to_csv(OUTPUT_FILES["disease_rank"], index=False)
        logger.info(f"  ✓ {OUTPUT_FILES['disease_rank']} ({len(disease_rank_df)} rows)")
        
        gene_edges_df.to_csv(OUTPUT_FILES["gene_edges"], index=False)
        logger.info(f"  ✓ {OUTPUT_FILES['gene_edges']} ({len(gene_edges_df)} rows)")
        
        gene_rank_df.to_csv(OUTPUT_FILES["gene_rank"], index=False)
        logger.info(f"  ✓ {OUTPUT_FILES['gene_rank']} ({len(gene_rank_df)} rows)")
        
    except Exception as e:
        logger.critical(f"Failed to export CSV files: {str(e)}")
        raise
    
    # ========================================================================
    # STEP 5: Print and log summary
    # ========================================================================
    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Phenotypes processed: {len(term_df)}")
    logger.info(f"Disease associations collected: {len(disease_edges_df)}")
    logger.info(f"Unique diseases ranked: {len(disease_rank_df)}")
    logger.info(f"  - Range: {disease_rank_df['matched_hpo_count'].min()}-{disease_rank_df['matched_hpo_count'].max()} matched phenotypes")
    logger.info(f"Gene associations collected: {len(gene_edges_df)}")
    logger.info(f"Unique genes ranked: {len(gene_rank_df)}")
    logger.info(f"  - Range: {gene_rank_df['matched_hpo_count'].min()}-{gene_rank_df['matched_hpo_count'].max()} matched phenotypes")
    logger.info("=" * 80)
    
    # Print top matches
    logger.info("\n" + "=" * 80)
    logger.info("TOP 20 DISEASE MATCHES (ranked by phenotype overlap)")
    logger.info("=" * 80)
    print(disease_rank_df.head(20)[["disease_id", "disease_name", "matched_hpo_count", 
                                      "matched_hpo_ids", "source"]].to_string(index=False))
    
    logger.info("\n" + "=" * 80)
    logger.info("TOP 20 GENE MATCHES (ranked by phenotype overlap)")
    logger.info("=" * 80)
    print(gene_rank_df.head(20)[["gene_id", "gene_symbol", "gene_name", 
                                   "matched_hpo_count", "matched_hpo_ids", "association_type"]].to_string(index=False))
    
    logger.info("\n" + "=" * 80)
    logger.info("✓ PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"Pipeline failed with error: {str(e)}", exc_info=True)
        raise
