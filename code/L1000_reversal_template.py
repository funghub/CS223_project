import requests
import pandas as pd

up_genes = [
    "GENE1",
    "GENE2",
    "GENE3",
]

down_genes = [
    "GENE4",
    "GENE5",
    "GENE6",
]

payload = {
    "data": {
        "upGenes": up_genes,
        "dnGenes": down_genes
    },
    "config": {
        "aggravate": False,      # False = reverse mode
        "searchMethod": "geneSet",
        "share": False,
        "combination": False,
        "db-version": "latest"
    },
    "metadata": [
        {
            "key": "description",
            "value": "PDAC tumor vs normal CD8 T-cell DEG signature"
        }
    ]
}

url = "https://maayanlab.cloud/L1000CDS2/query"

response = requests.post(url, json=payload)
response.raise_for_status()

result = response.json()

rows = []

for hit in result.get("topMeta", []):
    rows.append({
        "compound": hit.get("pert_desc"),
        "score": hit.get("score"),
        "cell_line": hit.get("cell_id"),
        "dose": hit.get("pert_dose"),
        "dose_unit": hit.get("pert_dose_unit"),
        "time": hit.get("pert_time"),
        "time_unit": hit.get("pert_time_unit"),
        "signature_id": hit.get("sig_id")
    })

df_lincs = pd.DataFrame(rows)

print(df_lincs.head(20))

df_lincs.to_csv(
    "PDAC_CD8_L1000_reverse_hits.csv",
    index=False
)