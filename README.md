# TM-Training

## About

TM-Training (Tiered Memory-based DNN Training) is an energy-efficient DNN acceleration system based on a flash-based tiered memory system. TM-Training considers a two-tier memory system with HBM DRAM as Tier 1 and NAND Flash as Tier 2.

Conventional data placement policies for two-tier memory systems significantly increase data migration between memory tiers, constituting a substantial portion of the energy consumption in the entire memory system. This tendency becomes more pronounced as the Tier 1 size diminishes. DNN training workloads exhibit the characteristic of repeatedly performing the same operation, so memory access behaviors of a DNN training workload are highly static and predictable. TM-Training leverages these characteristics with a new data placement strategy:

- **Proactive data placement.** TM-Training proactively promotes only hot data or data that cannot be prefetched from Tier 2 to on-chip SRAM within computation time to Tier 1, minimizing data migration between memory tiers.
- **Data-splitting scheme.** TM-Training splits and stores a tensor in both Tier 1 and Tier 2 as needed, storing only the necessary amount of the data in Tier 1. This approach leverages the bandwidth of Tier 1 and Tier 2 for prefetching the data to on-chip SRAM buffers.
- **Request timing monitor and data placement manager.** The request timing monitor measures three timing values: the earliest time at which on-chip SRAM buffers can store the data, the time at which the Matrix Multiplication Unit (MXU) utilizes the data, and the time at which the operations using the data finish. The data placement manager utilizes these timing values and other information, such as memory bandwidth and data size, to determine the data placement.

## TM-Training Overview
The figure below shows an overview of TM-Training.

<p align="center">
    <img src="docs/tm-training_overview.png" width="800"/>
</p>

## Requirements

- Python 3 (tested with 3.12)
- NumPy, PyYAML

```bash
pip install numpy pyyaml
```

The simulator does not need an NPU, a GPU, or CUDA. SCALE-Sim v2 is included under `src/scalesim`. Its extra dependencies (`src/scalesim/requirements.txt`) are only needed for the optional `validate-scalesim` command.

## Input

Each experiment is set by YAML files in `input_files/tm_config/`:

- `System Configuration` (`system/`): TPU v4-like accelerator (MXUs, CMEM / VMEM), HBM and SSD bandwidth, number of SSDs, and energy parameters.
- `Model Configuration` (`models/`): dimensions of PaLM, GPT-3, Chinchilla, T5, and BERT-Large.
- `Workload Configuration` (`workloads/`): batch size, sequence length, parallelism, and tensor rules.
- `Experiment Configuration` (`experiments/`): combines the files above and sets the Tier 1 capacity ratio, the architectures to compare, and the simulation options.

GEMM shapes and the systolic-array configuration are in `input_files/topologies/` and `input_files/scalesim_config/`.

Bundled workloads: `palm_train.yaml`, `gpt3_train.yaml`, `chinchilla_train.yaml`, `t5_train.yaml`, `bert_train.yaml`.

## Output

Results are written to `output_files/`:

```
output_files/
├── scalesim_results/<exp>/
│   └── op_costs.csv          # per-GEMM compute cycles, SRAM accesses, and MACs
└── total_results/<exp>/
    ├── summary.csv           # runtime, throughput, energy, and migration metrics
    ├── energy_breakdown.csv  # dynamic and static energy breakdown
    ├── data_sizes.csv        # per-layer and per-iteration tensor sizes
    ├── split_ratios.csv      # TM-Training data-splitting decisions
    └── timeline_*.csv        # per-operation timeline (with --timeline)
```

- `Performance`: training iteration time, throughput (TFLOPS), and stall time.
- `Energy Efficiency`: total energy and throughput per watt, also normalized to the HBM-only system.
- `Data Movement`: inter-tier migration (promotion / demotion) and Tier 1 / Tier 2 read and write volumes.

## Quick Start

All commands run from `src/`.

```bash
cd src

# 1. Full PaLM configuration (Tier 1 = 12.5% of the 32 GB off-chip memory)
python3 -m tmt_sim.run run palm_train.yaml

# 2. Sweep the Tier 1 capacity ratio
python3 -m tmt_sim.run run palm_train.yaml --tier1 0.75 0.5 0.25 0.125 0.05 0.025

# 3. Selected architectures, with per-operation timelines
python3 -m tmt_sim.run run palm_train.yaml --archs tm_training ideal --timeline
```

`--ssds N` changes the number of SSDs, `--bw-scale X` scales Tier 2 bandwidth, and `--batch-scale 2` doubles the batch size. Run `python3 -m tmt_sim.run run --help` for all options.

Compared architectures:

| arch | Description |
|---|---|
| `hbm_only` | All data in HBM (normalization baseline) |
| `hor_off`, `hor_on` | Horizontally-tiered memory, offline-optimal / online placement (Section 2) |
| `ver_off`, `ver_on` | Vertically-tiered memory, offline-optimal / online placement (Section 2) |
| `sentinel`, `autotm`, `deeptm` | Prior work (Sentinel, AutoTM, DeepTM) |
| `tm_training` | TM-Training |
| `tm_training_off` | TM-Training with the offline-optimal replacement policy |
| `ideal` | Oracle data placement |

## Citation

If you use TM-Training in your research, please cite our paper:

```bibtex
@article{park2025tmtraining,
  author  = {Park, Jaeyong and Choi, Sangun and Kim, Jongmin and
             Koo, Gunjae and Yoon, Myung Kuk and Oh, Yunho},
  title   = {{TM-Training}: An Energy-Efficient Tiered Memory System for Deep
             Learning Training in {NPUs}},
  journal = {ACM Transactions on Storage},
  volume  = {21},
  number  = {4},
  pages   = {1--26},
  year    = {2025},
  doi     = {10.1145/3721484}
}
```
