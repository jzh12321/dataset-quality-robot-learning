from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="lerobot/stanford_hydra_dataset",
    repo_type="dataset",
    local_dir="data/raw/stanford_hydra_dataset"
)