# Cluster Setup Guide

## 1. Host Preparation (Every DGX Spark Node)

1. **Reclaim display memory (`~1.5 GiB`):**
   ```bash
   sudo systemctl mask gdm3 && sudo systemctl stop gdm3
   ```
2. **Disable swap & NVMe APST sleep stalls, and synchronize clocks:**
   ```bash
   sudo ./scripts/configure-swap
   sudo ./scripts/configure-nvme-sleep
   sudo ./scripts/configure-time-sync
   ```
3. **(Recommended for `tp3-triangle` full 1M context) Install the 64 KiB kernel & Christopher Owen's `dgx-spark-memory-saver`:**
   ```bash
   sudo ./scripts/install-64k-kernel
   sudo ./scripts/install-memory-saver
   ```
   *(If running the stock `4 KiB` NVIDIA kernel without Memory Saver, select `bin/spark site shape tp3-triangle-4k --apply` for the `524,288`-context / `8.0 GiB` KV profile.)*

## 2. Site Node Map (`config/nodes.json`)

Copy the template matching your physical cabling and edit node hostnames, management IPs, and ConnectX-7 `/24` cable subnets:

```bash
# 3-node switchless triangle (default):
cp config/nodes.example.json config/nodes.json
bin/spark site shape tp3-triangle --apply

# Or 4-node switchless ring:
cp config/examples/nodes-ring4.json config/nodes-ring4.local.json
bin/spark site shape tp4-ring --apply
```

Verify offline and live topology + RDMA GIDs:

```bash
bin/spark doctor --live
```

## 3. Model Weights (`mistralai/NemoChonk-Flash-422B-A24B-Preview`)

Download the pinned snapshot (`5941d164b2d55751022d52304750b9878eafac29`, `240.52 GiB`) into each node's Hugging Face hub cache:

```bash
bin/spark doctor --download
```

If your site stores the checkpoint in a custom flat directory (containing `params.json`, `tekken.json`, and `consolidated-*.safetensors`), create `config/site.json` (git-ignored) with:

```json
{
  "shape": "tp3-triangle",
  "model_override": {
    "snapshot": "/path/to/NemoChonk-Flash-422B-A24B-Preview"
  }
}
```

## 4. Build, Sync, and Start

Run the BuildKit build on an **idle** DGX Spark (`>= 64 GiB` `MemAvailable`):

```bash
bin/spark build prepare
bin/spark build check
bin/spark build image --apply
bin/spark cluster sync --apply
bin/spark cluster start --apply
```

Check live container health and memory headroom at any time with:

```bash
bin/spark status
```
