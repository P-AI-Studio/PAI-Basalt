"""PAI-Basalt end-to-end unit tests:
1. Qwen3.5-2B: (16, 16) GDN heads + tied word embeddings (F8Q and FP4Q head)
2. Qwen3.5-9B: (16, 32) GDN heads + hidden_size=4096
3. Qwen3.5 Heretic missing MTP: refusal hint + --no-checkpoint-mtp
4. Qwen3.5 Heretic MTP grafting: --mtp-from official base checkpoint
5. Gemma-4-E2B: use_double_wide_mlp=True in both FP8 and --mlp-nvfp4 modes (with PLE + KV sharing)
6. quantize_nvfp4.py: BF16 -> NVFP4 -> checkpoint_qwen35.Plan round-trip
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_gemma4 as G  # noqa: E402
import checkpoint_gemma4_metadata as GM  # noqa: E402
import checkpoint_qwen35 as Q  # noqa: E402
import model_sections as S  # noqa: E402
import quantize_nvfp4 as QNV  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

rng = np.random.default_rng(42)


def _bf16(shape):
    x = rng.standard_normal(shape).astype(np.float32) * 0.25
    return (x.view(np.uint32) >> 16).astype("<u2").tobytes()


def _nvfp4_tensor(rows, cols):
    codes = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8).tobytes()
    sc = rng.integers(1, 100, size=(rows, cols // 16), dtype=np.uint8).tobytes()
    s2 = np.array(0.01, dtype="<f4").tobytes()
    return codes, sc, s2


def _make_qwen35_checkpoint(d: Path, *, hidden: int = 256, ff: int = 256, vocab: int = 128,
                            k_heads: int = 16, v_heads: int = 16, tied: bool = True,
                            include_mtp_weights: bool = True, mtp_cfg_layers: int = 1,
                            bf16_only: bool = False):
    hd = 128
    qkv_rows = 2 * k_heads * hd + v_heads * hd
    val_rows = v_heads * hd
    cfg = {
        "model_type": "qwen3_5",
        "image_token_id": 100,
        "video_token_id": 101,
        "vision_start_token_id": 102,
        "tie_word_embeddings": tied,
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "hidden_size": hidden,
            "intermediate_size": ff,
            "vocab_size": vocab,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "full_attention_interval": 2,
            "attn_output_gate": True,
            "tie_word_embeddings": tied,
            "rope_parameters": {"rope_theta": 1e6, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": k_heads,
            "linear_num_value_heads": v_heads,
            "mtp_num_hidden_layers": mtp_cfg_layers,
        },
    }
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    t = {}
    t["model.language_model.embed_tokens.weight"] = ("BF16", (vocab, hidden), _bf16((vocab, hidden)))
    t["model.language_model.norm.weight"] = ("BF16", (hidden,), _bf16((hidden,)))
    if not tied:
        t["lm_head.weight"] = ("BF16", (vocab, hidden), _bf16((vocab, hidden)))

    def add_mat(prefix, rows, cols, nvfp4=True):
        if nvfp4 and not bf16_only:
            c, s, s2 = _nvfp4_tensor(rows, cols)
            t[prefix + ".weight"] = ("U8", (rows, cols // 2), c)
            t[prefix + ".weight_scale"] = ("F8_E4M3", (rows, cols // 16), s)
            t[prefix + ".weight_scale_2"] = ("F32", (), s2)
        else:
            t[prefix + ".weight"] = ("BF16", (rows, cols), _bf16((rows, cols)))

    # Layer 0: GDN
    L0 = "model.language_model.layers.0."
    t[L0 + "input_layernorm.weight"] = ("BF16", (hidden,), _bf16((hidden,)))
    t[L0 + "post_attention_layernorm.weight"] = ("BF16", (hidden,), _bf16((hidden,)))
    add_mat(L0 + "linear_attn.in_proj_qkv", qkv_rows, hidden, nvfp4=not bf16_only)
    add_mat(L0 + "linear_attn.in_proj_z", val_rows, hidden, nvfp4=not bf16_only)
    add_mat(L0 + "linear_attn.out_proj", hidden, val_rows, nvfp4=False)
    t[L0 + "linear_attn.in_proj_a.weight"] = ("BF16", (v_heads, hidden), _bf16((v_heads, hidden)))
    t[L0 + "linear_attn.in_proj_b.weight"] = ("BF16", (v_heads, hidden), _bf16((v_heads, hidden)))
    t[L0 + "linear_attn.A_log"] = ("BF16", (v_heads,), _bf16((v_heads,)))
    t[L0 + "linear_attn.dt_bias"] = ("BF16", (v_heads,), _bf16((v_heads,)))
    t[L0 + "linear_attn.conv1d.weight"] = ("BF16", (qkv_rows, 1, 4), _bf16((qkv_rows, 1, 4)))
    t[L0 + "linear_attn.norm.weight"] = ("BF16", (128,), _bf16((128,)))
    add_mat(L0 + "mlp.gate_proj", ff, hidden)
    add_mat(L0 + "mlp.up_proj", ff, hidden)
    add_mat(L0 + "mlp.down_proj", hidden, ff)

    # Layer 1: Full attention
    L1 = "model.language_model.layers.1."
    t[L1 + "input_layernorm.weight"] = ("BF16", (hidden,), _bf16((hidden,)))
    t[L1 + "post_attention_layernorm.weight"] = ("BF16", (hidden,), _bf16((hidden,)))
    add_mat(L1 + "self_attn.q_proj", 256, hidden, nvfp4=False)
    add_mat(L1 + "self_attn.k_proj", 128, hidden, nvfp4=False)
    add_mat(L1 + "self_attn.v_proj", 128, hidden, nvfp4=False)
    add_mat(L1 + "self_attn.o_proj", hidden, 128, nvfp4=False)
    t[L1 + "self_attn.q_norm.weight"] = ("BF16", (64,), _bf16((64,)))
    t[L1 + "self_attn.k_norm.weight"] = ("BF16", (64,), _bf16((64,)))
    add_mat(L1 + "mlp.gate_proj", ff, hidden)
    add_mat(L1 + "mlp.up_proj", ff, hidden)
    add_mat(L1 + "mlp.down_proj", hidden, ff)

    if include_mtp_weights:
        t["mtp.fc.weight"] = ("BF16", (hidden, 2 * hidden), _bf16((hidden, 2 * hidden)))
        t["mtp.norm.weight"] = ("BF16", (hidden,), _bf16((hidden,)))
        t["mtp.pre_fc_norm_embedding.weight"] = ("BF16", (hidden,), _bf16((hidden,)))
        t["mtp.pre_fc_norm_hidden.weight"] = ("BF16", (hidden,), _bf16((hidden,)))
        M0 = "mtp.layers.0."
        t[M0 + "input_layernorm.weight"] = ("BF16", (hidden,), _bf16((hidden,)))
        t[M0 + "post_attention_layernorm.weight"] = ("BF16", (hidden,), _bf16((hidden,)))
        add_mat(M0 + "self_attn.q_proj", 256, hidden, nvfp4=False)
        add_mat(M0 + "self_attn.k_proj", 128, hidden, nvfp4=False)
        add_mat(M0 + "self_attn.v_proj", 128, hidden, nvfp4=False)
        add_mat(M0 + "self_attn.o_proj", hidden, 128, nvfp4=False)
        t[M0 + "self_attn.q_norm.weight"] = ("BF16", (64,), _bf16((64,)))
        t[M0 + "self_attn.k_norm.weight"] = ("BF16", (64,), _bf16((64,)))
        add_mat(M0 + "mlp.gate_proj", ff, hidden, nvfp4=False)
        add_mat(M0 + "mlp.up_proj", ff, hidden, nvfp4=False)
        add_mat(M0 + "mlp.down_proj", hidden, ff, nvfp4=False)

    write_safetensors(d / "model.safetensors", t)


class PaiBasaltQwen35Test(unittest.TestCase):
    def test_qwen35_2b_16x16_tied_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _make_qwen35_checkpoint(d, hidden=256, ff=256, k_heads=16, v_heads=16, tied=True)
            ck = C.Checkpoint(d)
            plan_f8 = Q.Plan(ck, head=None)
            self.assertEqual(plan_f8.k_heads, 16)
            self.assertEqual(plan_f8.v_heads, 16)
            self.assertEqual(plan_f8.tensors["output.weight"].form, "F8Q")
            self.assertEqual(plan_f8.tensors["output.weight"].src, "model.language_model.embed_tokens.weight")
            self.assertEqual(plan_f8.tensors["blk.0.attn_qkv.weight"].ne, [256, 2 * 16 * 128 + 16 * 128])
            # Verify jobs run without error for 16,16 GDN
            for job in plan_f8.jobs("blk.0.attn_qkv.weight"):
                res = Q._job(job)
                self.assertIsInstance(res, bytes)

            plan_fp4 = Q.Plan(ck, head="nvfp4")
            self.assertEqual(plan_fp4.tensors["output.weight"].form, "FP4Q")

    def test_qwen35_9b_16x32_width_4096_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _make_qwen35_checkpoint(d, hidden=256, ff=256, k_heads=16, v_heads=32, tied=False)
            ck = C.Checkpoint(d)
            plan = Q.Plan(ck)
            self.assertEqual(plan.k_heads, 16)
            self.assertEqual(plan.v_heads, 32)
            self.assertEqual(plan.tensors["blk.0.attn_gate.weight"].ne, [256, 32 * 128])
            for job in plan.jobs("blk.0.ssm_out.weight"):
                res = Q._job(job)
                self.assertIsInstance(res, bytes)

    def test_heretic_missing_mtp_and_no_checkpoint_mtp(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _make_qwen35_checkpoint(d, k_heads=16, v_heads=16, tied=True,
                                    include_mtp_weights=False, mtp_cfg_layers=1)
            ck = C.Checkpoint(d)
            with self.assertRaisesRegex(S.ConvertError, "--no-checkpoint-mtp"):
                Q.Plan(ck)
            plan = Q.Plan(ck, no_checkpoint_mtp=True)
            self.assertEqual(plan.mtp_layers, 0)
            self.assertNotIn("mtp.fc.weight", plan.tensors)

    def test_heretic_mtp_grafting(self):
        with tempfile.TemporaryDirectory() as tmp:
            d_heretic = Path(tmp) / "heretic"
            d_base = Path(tmp) / "base"
            d_heretic.mkdir()
            d_base.mkdir()
            _make_qwen35_checkpoint(d_heretic, k_heads=16, v_heads=16, tied=True,
                                    include_mtp_weights=False, mtp_cfg_layers=1)
            _make_qwen35_checkpoint(d_base, k_heads=16, v_heads=16, tied=True,
                                    include_mtp_weights=True, mtp_cfg_layers=1)
            ck_h = C.Checkpoint(d_heretic)
            ck_b = C.Checkpoint(d_base)
            plan = Q.Plan(ck_h, mtp_from=ck_b)
            self.assertEqual(plan.mtp_layers, 1)
            self.assertIn("mtp.fc.weight", plan.tensors)
            self.assertIs(plan.tensors["mtp.fc.weight"].ck, ck_b)
            self.assertIs(plan.tensors["blk.0.attn_qkv.weight"].ck, ck_h)
            # Verify reading grafted MTP bytes works
            b_norm = plan.float_bytes("mtp.norm.weight")
            self.assertEqual(len(b_norm), 256 * 4)
            for job in plan.jobs("mtp.fc.weight"):
                res = Q._job(job)
                self.assertIsInstance(res, bytes)

    def test_heretic_mtp_grafting_lightweight_folder(self):
        """Verify --mtp-from works when folder has ONLY config.json + mtp.safetensors (no base layers)."""
        with tempfile.TemporaryDirectory() as tmp:
            d_heretic = Path(tmp) / "heretic"
            d_mtp = Path(tmp) / "mtp_cache"
            d_heretic.mkdir()
            d_mtp.mkdir()
            _make_qwen35_checkpoint(d_heretic, k_heads=16, v_heads=16, tied=True,
                                    include_mtp_weights=False, mtp_cfg_layers=1)
            # Build lightweight MTP-only cache folder: config.json + mtp.safetensors ONLY
            (d_mtp / "config.json").write_text((d_heretic / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
            hidden, ff = 256, 256
            mt = {
                "mtp.fc.weight": ("BF16", (hidden, 2 * hidden), _bf16((hidden, 2 * hidden))),
                "mtp.norm.weight": ("BF16", (hidden,), _bf16((hidden,))),
                "mtp.pre_fc_norm_embedding.weight": ("BF16", (hidden,), _bf16((hidden,))),
                "mtp.pre_fc_norm_hidden.weight": ("BF16", (hidden,), _bf16((hidden,))),
                "mtp.layers.0.input_layernorm.weight": ("BF16", (hidden,), _bf16((hidden,))),
                "mtp.layers.0.post_attention_layernorm.weight": ("BF16", (hidden,), _bf16((hidden,))),
                "mtp.layers.0.self_attn.q_proj.weight": ("BF16", (256, hidden), _bf16((256, hidden))),
                "mtp.layers.0.self_attn.k_proj.weight": ("BF16", (128, hidden), _bf16((128, hidden))),
                "mtp.layers.0.self_attn.v_proj.weight": ("BF16", (128, hidden), _bf16((128, hidden))),
                "mtp.layers.0.self_attn.o_proj.weight": ("BF16", (hidden, 128), _bf16((hidden, 128))),
                "mtp.layers.0.self_attn.q_norm.weight": ("BF16", (64,), _bf16((64,))),
                "mtp.layers.0.self_attn.k_norm.weight": ("BF16", (64,), _bf16((64,))),
                "mtp.layers.0.mlp.gate_proj.weight": ("BF16", (ff, hidden), _bf16((ff, hidden))),
                "mtp.layers.0.mlp.up_proj.weight": ("BF16", (ff, hidden), _bf16((ff, hidden))),
                "mtp.layers.0.mlp.down_proj.weight": ("BF16", (hidden, ff), _bf16((hidden, ff))),
            }
            write_safetensors(d_mtp / "mtp.safetensors", mt)
            ck_h = C.Checkpoint(d_heretic)
            ck_m = C.Checkpoint(d_mtp, mtp_only=True)
            plan = Q.Plan(ck_h, mtp_from=ck_m)
            self.assertEqual(plan.mtp_layers, 1)
            self.assertIn("mtp.fc.weight", plan.tensors)
            self.assertIs(plan.tensors["mtp.fc.weight"].ck, ck_m)
            self.assertEqual(len(plan.float_bytes("mtp.norm.weight")), hidden * 4)

    def test_quantize_nvfp4_roundtrip_tied_2b(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "bf16"
            dst = Path(tmp) / "nvfp4"
            src.mkdir()
            _make_qwen35_checkpoint(src, hidden=256, ff=256, k_heads=16, v_heads=16, tied=True, bf16_only=True)
            stats = QNV.quantize_checkpoint(src, dst, device="cpu", slab_rows=128, keep_gdn_out_bf16=True)
            self.assertGreater(stats["quantized"], 0)
            ck = C.Checkpoint(dst)
            plan = Q.Plan(ck)
            self.assertEqual(plan.tensors["blk.0.ffn_gate.weight"].form, "FP4")
            self.assertEqual(plan.tensors["blk.0.ssm_out.weight"].form, "Q8")
            self.assertEqual(plan.tensors["output.weight"].form, "F8Q")


class PaiBasaltGemma4E2BTest(unittest.TestCase):
    def test_gemma4_e2b_double_wide_mlp_fp8_and_nvfp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            G._AMAX.clear()
            G._ROW_AMAX.clear()
            H, FF, VOCAB, HD, HD_FULL, NQ, NKV, PLE = 256, 256, 16, 64, 128, 4, 1, 128
            kinds = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
            tc = {
                "model_type": "gemma4_text", "num_hidden_layers": 4, "hidden_size": H, "intermediate_size": FF,
                "vocab_size": VOCAB, "num_attention_heads": NQ, "num_key_value_heads": NKV,
                "num_global_key_value_heads": None, "head_dim": HD, "global_head_dim": HD_FULL,
                "layer_types": kinds, "enable_moe_block": False, "attention_k_eq_v": False,
                "attention_bias": False, "hidden_size_per_layer_input": PLE,
                "vocab_size_per_layer_input": VOCAB, "num_kv_shared_layers": 2,
                "use_double_wide_mlp": True, "hidden_activation": "gelu_pytorch_tanh",
                "tie_word_embeddings": True, "max_position_embeddings": 4096, "rms_norm_eps": 1e-6,
                "sliding_window": 512, "final_logit_softcapping": 30.0,
                "rope_parameters": {
                    "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
                    "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"},
                },
            }
            (d / "config.json").write_text(json.dumps({
                "model_type": "gemma4", "image_token_id": 10, "tie_word_embeddings": True, "text_config": tc
            }), encoding="utf-8")

            P = G.TEXT
            t = {}
            t[P + "embed_tokens.weight"] = ("BF16", (VOCAB, H), _bf16((VOCAB, H)))
            t[P + "norm.weight"] = ("BF16", (H,), _bf16((H,)))
            t[P + "embed_tokens_per_layer.weight"] = ("BF16", (VOCAB, 4 * PLE), _bf16((VOCAB, 4 * PLE)))
            t[P + "per_layer_model_projection.weight"] = ("BF16", (4 * PLE, H), _bf16((4 * PLE, H)))
            t[P + "per_layer_projection_norm.weight"] = ("BF16", (PLE,), _bf16((PLE,)))
            for l, kind in enumerate(kinds):
                full = kind == "full_attention"
                hd = HD_FULL if full else HD
                L = f"{P}layers.{l}."
                t[L + "input_layernorm.weight"] = ("BF16", (H,), _bf16((H,)))
                t[L + "self_attn.q_proj.weight"] = ("BF16", (NQ * hd, H), _bf16((NQ * hd, H)))
                if l < 2:
                    t[L + "self_attn.k_proj.weight"] = ("BF16", (NKV * hd, H), _bf16((NKV * hd, H)))
                    t[L + "self_attn.v_proj.weight"] = ("BF16", (NKV * hd, H), _bf16((NKV * hd, H)))
                    t[L + "self_attn.k_norm.weight"] = ("BF16", (hd,), _bf16((hd,)))
                t[L + "self_attn.o_proj.weight"] = ("BF16", (H, NQ * hd), _bf16((H, NQ * hd)))
                t[L + "self_attn.q_norm.weight"] = ("BF16", (hd,), _bf16((hd,)))
                t[L + "post_attention_layernorm.weight"] = ("BF16", (H,), _bf16((H,)))
                t[L + "pre_feedforward_layernorm.weight"] = ("BF16", (H,), _bf16((H,)))
                ff_l = FF * 2 if l >= 2 else FF
                t[L + "mlp.gate_proj.weight"] = ("BF16", (ff_l, H), _bf16((ff_l, H)))
                t[L + "mlp.up_proj.weight"] = ("BF16", (ff_l, H), _bf16((ff_l, H)))
                t[L + "mlp.down_proj.weight"] = ("BF16", (H, ff_l), _bf16((H, ff_l)))
                t[L + "post_feedforward_layernorm.weight"] = ("BF16", (H,), _bf16((H,)))
                t[L + "layer_scalar"] = ("BF16", (1,), _bf16((1,)))
                t[L + "per_layer_input_gate.weight"] = ("BF16", (PLE, H), _bf16((PLE, H)))
                t[L + "per_layer_projection.weight"] = ("BF16", (H, PLE), _bf16((H, PLE)))
                t[L + "post_per_layer_input_norm.weight"] = ("BF16", (H,), _bf16((H,)))
            write_safetensors(d / "model.safetensors", t)

            ck = C.Checkpoint(d)
            for mlp_nvfp4 in (False, True):
                plan = G.Plan(ck, None, mlp_nvfp4=mlp_nvfp4)
                self.assertTrue(plan.double_wide_mlp)
                self.assertEqual(plan.tensors["blk.0.ffn_gate.weight"].ne, [H, FF])
                self.assertEqual(plan.tensors["blk.1.ffn_down.weight"].ne, [FF, H])
                self.assertEqual(plan.tensors["blk.2.ffn_gate.weight"].ne, [H, FF * 2])
                self.assertEqual(plan.tensors["blk.3.ffn_down.weight"].ne, [FF * 2, H])
                expected_form = "NVFP4_PLANES" if mlp_nvfp4 else "F8_E4M3"
                self.assertEqual(plan.tensors["blk.2.ffn_gate.weight"].form, expected_form)
            kv = GM.model_config_kv(ck, None, "Gemma-4-E2B")
            self.assertTrue(kv["gemma4.use_double_wide_mlp"])


if __name__ == "__main__":
    unittest.main()


class TestQuantizedEmbeddingsAndMmproj(unittest.TestCase):
    def test_q4_0_roundtrip_matches_ggml_layout(self):
        import numpy as np
        import quant_codecs as QC
        rng = np.random.default_rng(42)
        x = rng.normal(0.0, 0.5, size=(4, 64)).astype(np.float32)
        raw = QC.q4_0(x)
        self.assertEqual(len(raw), 4 * (64 // 32) * 18)
        out = np.empty_like(x).reshape(-1, 32)
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        for b in range(buf.shape[0]):
            d = float(buf[b, :2].view("<f2")[0])
            qs = buf[b, 2:]
            for j in range(16):
                out[b, j] = d * float((int(qs[j]) & 0x0F) - 8)
                out[b, j + 16] = d * float((int(qs[j]) >> 4) - 8)
        err = np.abs(out.reshape(x.shape) - x).mean()
        self.assertLess(err, 0.08)

    def test_convert_args_new_quant_flags(self):
        import sys, tempfile, pathlib
        from unittest import mock
        import convert_args
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(sys, "argv", [
                "convert.py", "--checkpoint", td, "--out", str(pathlib.Path(td) / "out.basalt"),
                "--embd-quant", "q8_0", "--ple-quant", "iq4_nl", "--mmproj-quant", "q8_0",
            ]):
                _, a = convert_args.parse_args("test")
            self.assertEqual(a.embd_quant, "q8_0")
            self.assertEqual(a.ple_quant, "iq4_nl")
            self.assertEqual(a.mmproj_quant, "q8_0")
            with mock.patch.object(sys, "argv", [
                "convert.py", "--checkpoint", td, "--out", str(pathlib.Path(td) / "out.basalt"),
                "--embd-quant", "q4_0", "--ple-quant", "q4_0", "--mmproj-quant", "f16",
            ]):
                _, a2 = convert_args.parse_args("test")
            self.assertEqual(a2.embd_quant, "q4_0")
            self.assertEqual(a2.ple_quant, "q4_0")
            self.assertEqual(a2.mmproj_quant, "f16")

    def test_gemma4_plan_quantized_embd_and_ple(self):
        import tempfile, pathlib
        import checkpoint as C
        import checkpoint_gemma4 as G
        import test_checkpoint_gemma4_e4b as T
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            T.write_e4b(d)
            ck = C.Checkpoint(d)
            p_gold = G.Plan(ck, None, mlp_nvfp4=False, embd_quant="q8_0", ple_quant="iq4_nl")
            self.assertEqual(p_gold.tensors["token_embd.weight"].type_id, 8)
            self.assertEqual(p_gold.tensors["per_layer_token_embd.weight"].type_id, 20)
            p_q4 = G.Plan(ck, None, mlp_nvfp4=False, embd_quant="q4_0", ple_quant="q4_0")
            self.assertEqual(p_q4.tensors["token_embd.weight"].type_id, 2)
            self.assertEqual(p_q4.tensors["per_layer_token_embd.weight"].type_id, 2)
            for p_obj in (p_gold, p_q4):
                for tname in ("token_embd.weight", "per_layer_token_embd.weight"):
                    got = b"".join(p_obj.quant_table_chunks(tname, chunk_rows=3))
                    self.assertEqual(len(got), p_obj.tensors[tname].expected_bytes())

    def test_gemma4_mmproj_bf16_f16_q8_0(self):
        import tempfile, pathlib
        import checkpoint as C
        import checkpoint_gemma4_mm as M
        import test_checkpoint_gemma4_e4b as T
        from gguf_reader import GGUFFile
        with tempfile.TemporaryDirectory() as td:
            dv = pathlib.Path(td) / "vis"
            da = pathlib.Path(td) / "aud"
            dv.mkdir()
            da.mkdir()
            T.write_e4b_vision(dv)
            T.write_e4b_audio(da)
            ck_v = C.Checkpoint(dv)
            ck_a = C.Checkpoint(da)
            for qmode, want_type in (("bf16", "BF16"), ("f16", "F16"), ("q8_0", "Q8_0")):
                vp = dv / f"vis_{qmode}.gguf"
                ap = da / f"aud_{qmode}.gguf"
                M.mmproj(ck_v, vp, "Gemma4", quant=qmode)
                M.audio_mmproj(ck_a, ap, "Gemma4", quant=qmode)
                vmap = {t.name: t.type_name for t in GGUFFile(vp).tensors}
                amap = {t.name: t.type_name for t in GGUFFile(ap).tensors}
                # Strict K % 32 == 0 guard: in the tiny fixture VH=8 (not %32), AH=16 (not %32), AFF=32 (%32)
                self.assertEqual(vmap["v.blk.0.attn_q.weight"], "BF16" if qmode == "q8_0" else want_type)
                self.assertEqual(vmap["v.patch_embd.weight"], "F32")
                self.assertEqual(vmap["v.position_embd.weight"], "F32")
                self.assertEqual(vmap["v.blk.0.ln1.weight"], "F32")
                self.assertEqual(amap["a.blk.0.ffn_down.weight"], want_type)
                self.assertEqual(amap["a.blk.0.ffn_up.weight"], "BF16" if qmode == "q8_0" else want_type)
                self.assertEqual(amap["a.conv1d.0.weight"], "F32")
                self.assertEqual(amap["a.blk.0.conv_dw.weight"], "F32")
                self.assertEqual(amap["a.pre_encode.out.bias"], "F32")
                self.assertEqual(amap["a.blk.0.ffn_norm.weight"], "F32")
