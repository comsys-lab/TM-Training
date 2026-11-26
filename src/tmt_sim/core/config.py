"""Configuration loading (experiment -> system / model / workload YAML files)."""
import copy
import math
import os

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
INPUT_DIR = os.path.join(ROOT, 'input_files')
OUTPUT_DIR = os.path.join(ROOT, 'output_files')
TM_CONFIG_DIR = os.path.join(INPUT_DIR, 'tm_config')
SCALESIM_CFG_DIR = os.path.join(INPUT_DIR, 'scalesim_config')
TOPOLOGY_DIR = os.path.join(INPUT_DIR, 'topologies')
SCALESIM_SRC = os.path.join(ROOT, 'src', 'scalesim')

GB = 1 << 30
MB = 1 << 20
KB = 1 << 10

# tensor rule sets evaluated against the paper (Sec. 2 / 5.2: ~9 GB forward, ~22.5 GB backward per layer per chip)
TENSOR_RULES = {
    'P':          dict(store_scores=False, store_gelu=False, grad_bytes=2, store_dropout_mask=False),
    'S+P':        dict(store_scores=True,  store_gelu=False, grad_bytes=2, store_dropout_mask=False),
    'S+P+gelu':   dict(store_scores=True,  store_gelu=True,  grad_bytes=2, store_dropout_mask=False),
    'S+P+fp32g':  dict(store_scores=True,  store_gelu=False, grad_bytes=4, store_dropout_mask=False),
    'S+P+mask':   dict(store_scores=True,  store_gelu=False, grad_bytes=2, store_dropout_mask=True),
    'S+P+gelu+fp32g': dict(store_scores=True, store_gelu=True, grad_bytes=4, store_dropout_mask=False),
}
DEFAULT_TENSOR_RULES = 'S+P'


def _load(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def experiment_path(name):
    if os.path.isabs(name) and os.path.exists(name):
        return name
    p = os.path.join(TM_CONFIG_DIR, 'experiments', name)
    if not p.endswith('.yaml'):
        p += '.yaml'
    return p


class Config:
    """Merged configuration with derived quantities. `raw` keeps the merged dictionaries."""

    def __init__(self, exp_file, overrides=None):
        exp = _load(experiment_path(exp_file))
        self.exp = exp
        self.system = _load(os.path.join(TM_CONFIG_DIR, exp['system']))
        self.model = _load(os.path.join(TM_CONFIG_DIR, exp['model']))
        self.workload = _load(os.path.join(TM_CONFIG_DIR, exp['workload']))
        self.name = exp['name']
        self.overrides = overrides or {}
        self._derive()

    # ------------------------------------------------------------------
    def copy_with(self, **ov):
        c = copy.copy(self)
        c.overrides = dict(self.overrides, **ov)
        c._derive()
        return c

    def _derive(self):
        ov = self.overrides
        acc = self.system['accelerator']
        mem = self.system['memory']
        sim = self.exp.get('simulation', {}) or {}
        sens = dict(self.exp.get('sensitivity', {}) or {})
        for k in ('batch_scale', 'tier2_bw_scale'):
            if k in ov:
                sens[k] = ov[k]
        self.batch_scale = int(sens.get('batch_scale', 1))
        self.tier2_bw_scale = float(sens.get('tier2_bw_scale', 1.0))

        # accelerator
        self.clock_hz = acc['clock_mhz'] * 1e6
        self.dtype = acc['dtype_bytes']
        self.cores = acc['cores_per_chip']
        self.mxu_per_core = acc['mxu_per_core']
        self.array_rows, self.array_cols = acc['array_dim']
        self.pod_grid = tuple(acc['scalesim_pod_grid'])
        self.vmem = acc['vmem_mb_per_core'] * MB
        self.cmem = acc['cmem_mb'] * MB
        self.cmem_op_share = acc.get('cmem_op_share', 0.5)
        self.cmem_buffers = int(ov.get('cmem_buffers', acc.get('cmem_buffers', 2)))   # ops in flight (double buffering)
        self.sram_per_core = self.vmem + self.cmem / self.cores      # Alg. 2 "SRAMSize"
        # head: Get Q / K / V of a head share one off-chip pass of the layer input | none: one pass per GEMM
        self.attn_sharing = ov.get('attention_input_sharing', acc.get('attention_input_sharing', 'head'))
        self.col_mxus = self.array_cols * self.mxu_per_core         # Alg. 2 "ColMXUs"
        self.peak_flops = 2 * self.cores * self.mxu_per_core * self.array_rows * self.array_cols * self.clock_hz
        self.scalesim_cfg = os.path.join(SCALESIM_CFG_DIR, acc['scalesim_cfg'])

        # memory
        self.page = mem['page_kb'] * KB
        self.chunk = mem['chunk_kb'] * KB
        base_total = mem['total_capacity_gb'] * GB
        self.total_capacity = base_total * self.batch_scale          # Fig. 13: memory x2 with batch x2
        self.tier1_ratio = float(ov.get('tier1_ratio', self.exp.get('tier1_ratio', 0.125)))
        # Tier 1 size is defined on the base (32 GB) capacity; with batch x2 only Tier 2 grows (Sec. 5.1)
        self.tier1_capacity = self.tier1_ratio * base_total
        t1, t2 = mem['tier1'], mem['tier2']
        self.bw1 = t1['bandwidth_gbps'] * 1e9
        self.e1_base_pj_bit = t1['dynamic_pj_per_bit']
        self.e1_scale = float(ov.get('hbm_dynamic_scale', t1.get('dynamic_scale', 1)))
        self.e1_scale_scope = ov.get('hbm_dynamic_scale_scope', t1.get('dynamic_scale_scope', 'all'))
        self.e1_pj_bit = self.e1_base_pj_bit * self.e1_scale        # tiered systems (DPM uses this)
        self.e1_hbm_only_pj_bit = self.e1_pj_bit if self.e1_scale_scope == 'all' else self.e1_base_pj_bit
        ref = float(ov.get('static_ref_capacity_gb', mem.get('static_ref_capacity_gb', 1.0))) * GB
        self.p1_static_w_per_byte = float(t1['static_mw']) * 1e-3 / ref
        self.num_ssds = int(ov.get('num_ssds', t2.get('num_ssds', 1)))
        if t2.get('bandwidth_mode', 'pcie_peak') == 'pcie_peak':
            gen, lanes = t2['pcie']['gen'], t2['pcie']['lanes']
            gts = {3: 8, 4: 16, 5: 32, 6: 64}[gen]
            per_dir = gts * 1e9 * lanes * (128 / 130) / 8
            r_bw, w_bw = per_dir, per_dir
        else:
            r_bw, w_bw = t2['table2_gbps']['read'] * 1e9, t2['table2_gbps']['write'] * 1e9
        self.bw2_read = r_bw * self.num_ssds * self.tier2_bw_scale
        self.bw2_write = w_bw * self.num_ssds * self.tier2_bw_scale
        self.full_duplex = t2.get('full_duplex', True)
        # Tier 2 energy (analytical):
        #  - a (in-SSD DRAM buffer / Tier 2 capacity) fraction of the accesses hits the buffer -> DRAM energy
        #  - optional: NAND dynamic energy x (Tier 2 capacity / SSD device capacity)
        self.e2_nand_pj_bit = t2['dynamic_pj_per_bit']
        self.p2_static_w_per_byte = float(t2['static_mw']) * 1e-3 / ref
        self.ssd_dram_buffer = float(ov.get('ssd_dram_buffer_gb', t2.get('dram_buffer_gb', 0))) * GB
        self.ssd_dram_pj_bit = float(t2.get('dram_buffer_pj_per_bit', self.e1_base_pj_bit))
        self.ssd_device_capacity = float(ov.get('ssd_device_capacity_gb', t2.get('device_capacity_gb', 0))) * 1e9
        # values of the horizontal systems (Tier 2 = total - Tier 1); the DPM plans with these
        self.e2_pj_bit, self.p2_static_w = self.tier2_energy(self.total_capacity - self.tier1_capacity)

        on = self.system.get('onchip_energy', {})
        self.e_mac = on.get('mac_pj', 0.25) * 1e-12
        self.e_vmem = on.get('vmem_pj_per_byte', 0.6) * 1e-12
        self.e_cmem = on.get('cmem_pj_per_byte', 1.0) * 1e-12
        self.p_sram_static = on.get('sram_static_mw', 1500) * 1e-3
        self.calib_share = on.get('calibrate_offchip_share', None)

        # workload
        wl = self.workload
        self.seq = wl['seq_len']
        self.mp = wl['parallelism']['mp']
        self.chip_batch = int(wl['chip_batch']) * self.batch_scale
        assert self.chip_batch % self.cores == 0, 'chip batch must be divisible by the number of cores'
        self.gemm_split = ov.get('gemm_split', wl.get('gemm_split', 'pathways'))
        rules = ov.get('tensor_rules', wl.get('tensor_rules', 'auto'))
        if rules == 'auto':
            rules = DEFAULT_TENSOR_RULES
        self.tensor_rules_name = rules
        self.tensor_rules = TENSOR_RULES[rules]

        # model
        m = self.model
        self.hidden = m['hidden']
        self.heads = m['num_heads']
        self.head_dim = m['head_dim']
        self.ffn = m['ffn_hidden']
        self.layer_types = m['layer_types']
        self.heads_override = sim.get('heads_override')

        # simulation
        self.units = int(sim.get('units_per_layer_type', 2))
        self.lookahead = int(ov.get('lookahead_ops', sim.get('lookahead_ops', 2)))
        # hot data (Sec. 1 / 2: "promotes only hot data or data that cannot be prefetched from Tier 2 in time"):
        # tensors read by more than this many ops of a unit (static reuse count from the op graph)
        self.hot_reuse = int(ov.get('hot_reuse_threshold', sim.get('hot_reuse_threshold', 4)))
        # when dead tensors release their memory: op (right after the last use), phase (end of the forward /
        # backward pass of the layer; Sec. 2: "22.5 GB of [backward] data does not fit in Tier 1"), unit
        self.free_dead = ov.get('free_dead', sim.get('free_dead', 'phase'))
        self.oracle_iters = int(ov.get('oracle_refine_iters', sim.get('oracle_refine_iters', 4)))
        self.backend = (self.exp.get('scalesim') or {}).get('backend', 'analytical')
        tm = self.exp.get('tm_training', {}) or {}
        self.watermark = float(tm.get('evict_watermark', 0.9))
        self.pin_promoted = bool(tm.get('pin_promoted_until_use', True))
        self.rtm_skip_cold = bool(ov.get('rtm_skip_cold', tm.get('rtm_skip_cold', True)))
        # fraction of the Tier 2 bandwidth the DPM may plan with (1.0 = paper's Algorithm 1)
        self.tm_output_ratio = ov.get('tm_output_ratio', tm.get('output_ratio', 'max'))   # next | max
        self.tm_bw_margin = float(ov.get('tier2_bw_margin', tm.get('tier2_bw_margin', 1.0)))
        pw = self.exp.get('prior_work', {}) or {}
        # Sentinel: ops per migration interval (used data not needed in the next interval is demoted)
        self.autotm_tie = ov.get('autotm_tie', pw.get('autotm_tie', 'tier1'))     # tier1 | tier2
        self.sentinel_interval = int(ov.get('sentinel_interval_ops', pw.get('sentinel_interval_ops', 8)))
        self.ideal_div = int((self.exp.get('ideal') or {}).get('split_step_div', 16))
        self.archs = ov.get('archs', self.exp.get('archs'))

    # ------------------------------------------------------------------
    def per_chip_attention(self):
        """(heads on this chip, head dim on this chip) for the GEMM split."""
        heads = self.heads
        if self.gemm_split == 'pathways':
            h, dh = heads, self.head_dim // self.mp
        elif self.gemm_split == 'megatron':
            assert heads % self.mp == 0
            h, dh = heads // self.mp, self.head_dim
        else:
            raise ValueError(self.gemm_split)
        if self.heads_override:
            h = min(h, int(self.heads_override))
        return h, dh

    def tier2_energy(self, cap2):
        """(effective pJ/bit, static W) of Tier 2 when cap2 bytes of the SSDs are used as memory."""
        if cap2 <= 0:
            return 0.0, 0.0
        coeff = min(1.0, cap2 / self.ssd_device_capacity) if self.ssd_device_capacity > 0 else 1.0
        hit = min(1.0, self.ssd_dram_buffer / cap2)
        e2 = hit * self.ssd_dram_pj_bit + (1.0 - hit) * self.e2_nand_pj_bit * coeff
        return e2, self.p2_static_w_per_byte * cap2

    def ceil_page(self, nbytes):
        return int(math.ceil(nbytes / self.page)) * self.page

    def out_dir(self, kind, *sub):
        d = os.path.join(OUTPUT_DIR, kind, self.name, *sub)
        os.makedirs(d, exist_ok=True)
        return d
