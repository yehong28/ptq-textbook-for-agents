"""Check selected claims against parsed source. Only syntax trees and literals are read.

These tests pin observations at the reviewed revisions, including apparent defects.
A failed assertion after a revision change means the claim needs a new reading.
Run verify.py as well to check that the cited files match the pinned sources.
"""
import ast
import csv
import json
from pathlib import Path
import subprocess
import unittest


HERE = Path(__file__).resolve().parent
with (HERE / "inventory.tsv").open(encoding="utf8", newline="") as stream:
    rows = {int(r["row"]): r for r in csv.DictReader(stream, delimiter="\t")}


def read(n, name):
    return (HERE.parent / rows[n]["checkout"] / name).read_text(encoding="utf-8-sig")


def node(n, name, kind, line):
    tree = ast.parse(read(n, name), filename=name)
    matches = [t for t in ast.walk(tree) if isinstance(t, kind) and t.lineno == line]
    if len(matches) != 1:
        raise AssertionError(f"{name} L{line} has {len(matches)} nodes of type {kind.__name__}")
    return matches[0]


def calls(value, name):
    return [c for c in ast.walk(value) if isinstance(c, ast.Call) and ast.unparse(c.func) == name]


class PinnedClaims(unittest.TestCase):
    def test_037_keyword_not_in_signature(self):
        launch = "quant/quant_linear.py"
        imported = node(37, launch, ast.ImportFrom, 6)
        self.assertEqual(imported.module, "quant.quant_func")
        self.assertIn(("int_quant", None), [(k.name, k.asname) for k in imported.names])
        fn = node(37, "quant/quant_func.py", ast.FunctionDef, 132)
        self.assertEqual(fn.name, "int_quant")
        self.assertIsNone(fn.args.kwarg)
        formals = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        call, = calls(node(37, launch, ast.Assign, 53), fn.name)
        self.assertEqual({a.arg for a in call.keywords} - formals, {"bits"})
        self.assertIn("bit", formals)

    def test_048_string_flag_and_integer_condition(self):
        source = "solve_lat_const.py"
        split = node(48, source, ast.Assign, 117)
        self.assertEqual(ast.unparse(split.targets[0]), "(simple_key, qidx, simt)")
        self.assertEqual(ast.unparse(split.value.func), "name.split")
        separator = ast.literal_eval(split.value.args[0])
        choice = node(48, source, ast.IfExp, 120)
        self.assertEqual(ast.unparse(choice.test), "simt == 1")
        key = ast.literal_eval(choice.test.comparators[0])
        flags = [s.split(separator)[2] for s in ("q_0_0", "q_0_1")]
        self.assertEqual([ast.literal_eval(choice.body if f == key else choice.orelse)
                          for f in flags], ["False", "False"])

    def test_049_calibration_call_omits_cap(self):
        call, = calls(node(49, "packages/fasttransforms/pipeline.py", ast.Expr, 125),
                      "estimate_quantizer_ranges")
        self.assertEqual(len(call.args), 1)
        self.assertNotIn("max_num_batches", {k.arg for k in call.keywords})
        target = node(49, "packages/quant_tools/range_setting/core.py", ast.FunctionDef, 15)
        self.assertEqual(target.args.args[-1].arg, "max_num_batches")
        self.assertIsNone(ast.literal_eval(target.args.defaults[-1]))
        self.assertEqual(ast.unparse(node(49, "packages/quant_tools/range_setting/core.py",
                                         ast.Assign, 66).value), "len(calibration_loader)")

    def test_049_logits_kl_operands(self):
        branch = node(49, "packages/lm_tools/utils/train/kd_trainer.py", ast.If, 70)
        self.assertIn("jsd", ast.unparse(branch.test))
        expression = branch.body[0].value
        self.assertIsInstance(expression.op, ast.Div)
        self.assertEqual(ast.literal_eval(expression.right), 2)
        self.assertIsInstance(expression.left.op, ast.Add)
        self.assertCountEqual([tuple(map(ast.unparse, f.args)) for f in calls(expression, "kl_divergence")],
                              [("teacher_dist", "student_dist"), ("student_dist", "teacher_dist")])

    def test_058_packed_module_names(self):
        src = "e2e/checkpoint_utils/gptq_utils.py"
        groups = ast.literal_eval(node(58, src, ast.Assign, 298).value)
        # Compare against the names of a conventional Llama block.
        standard = {"self_attn." + p + "_proj" for p in ("k", "v", "q", "o")}
        standard |= {"mlp." + p + "_proj" for p in ("up", "gate", "down")}
        self.assertEqual({k for g in groups for k in g} - standard, {"self_attn.v_proj="})
        self.assertEqual(ast.unparse(node(58, src, ast.Assign, 307).value), "dict(layer.named_modules())")
        self.assertEqual(ast.unparse(node(58, src, ast.DictComp, 309).value), "full[n]")

    def test_064_suffix_start(self):
        select = node(64, "QuaRot/obr_utils.py", ast.Assign, 63)
        self.assertEqual(ast.unparse(select.value), "Q[:, int(0.5 * W.shape[1]):]")

    def test_065_converter_default_branch(self):
        command = "\n".join(read(65, "README.md").splitlines()[213:218])
        self.assertIn("--pv_fsdp_dir", command)
        self.assertNotIn("--monkeypatch_old_pickle", command)
        converter = "convert_legacy_model_format.py"
        flag, = calls(node(65, converter, ast.Expr, 142), "parser.add_argument")
        self.assertEqual(ast.literal_eval(flag.args[0]), "--monkeypatch_old_pickle")
        self.assertEqual({k.arg: ast.literal_eval(k.value) for k in flag.keywords}["action"], "store_true")
        first = node(65, converter, ast.If, 166)
        self.assertEqual(ast.unparse(first.test), "not args.monkeypatch_old_pickle")
        self.assertEqual(ast.unparse(first.body[0].value.args[1]), "args.quantized_model")
        self.assertEqual(ast.unparse(first.orelse[0].orelse[0].test), "args.pv_fsdp_dir")

    def test_081_calibration_and_benchmark(self):
        loop = node(81, "run_calib.py", ast.For, 37)
        self.assertIn("range(n_samples)", ast.unparse(loop.iter))
        self.assertEqual(ast.unparse(loop.body[0].value.func.value.slice),
                         "(:, i * 2048:(i + 1) * 2048)")
        self.assertTrue(calls(node(81, "serq/nn/linear.py", ast.Assign, 17), "torch.rand"))
        self.assertTrue(calls(node(81, "serq/nn/linear.py", ast.Assign, 30), "torch.rand"))

    def test_095_compensation_signs(self):
        entry = "quant_beta_llama.py"
        delta = node(95, entry, ast.Assign, 463)
        self.assertEqual(ast.unparse(delta), "delta_W = weight1.to(w.device).to(w.dtype) - w")
        pick = node(95, entry, ast.Assign, 513)
        self.assertEqual(ast.unparse(pick.value.args[0]), "delta_W")
        self.assertEqual(ast.literal_eval(pick.value.args[-1]), "top")
        score = node(95, entry, ast.Assign, 75)
        self.assertEqual(ast.unparse(score), "quantized_weight = weight1 + candidate")
        install = node(95, entry, ast.Assign, 526)
        self.assertEqual(ast.unparse(install), "weight1 = weight1 - best_candidate.to(weight1.device)")

    def test_098_precision_overwritten_before_collection(self):
        entry = "hessian_llama/get_hess_llama.py"
        arg, = calls(node(98, entry, ast.Expr, 46), "parser.add_argument")
        self.assertEqual(ast.literal_eval(arg.args[0]), "--fp64_accum")
        loop = node(98, entry, ast.For, 88)
        reset = node(98, entry, ast.Assign, 91)
        self.assertEqual(ast.unparse(reset), "args.fp64_accum = False")
        uses = calls(loop, "custom_linear_layer")
        self.assertEqual(len(uses), 7)
        for call in uses:
            self.assertLess(reset.lineno, call.lineno)
            self.assertEqual(ast.unparse(call.args[4]), "args.fp64_accum")

    def test_098_default_lut(self):
        entry = "quantize_llama/quantize_finetune_llama.py"
        values = {}
        for line in (49, 52, 53):
            arg, = calls(node(98, entry, ast.Expr, line), "parser.add_argument")
            values[ast.literal_eval(arg.args[0])[2:]] = next(
                ast.literal_eval(k.value) for k in arg.keywords if k.arg == "default")
        self.assertEqual(values, {"decode_mode": "lut", "tlut_bits": 0, "L": 16})
        create = node(98, entry, ast.Assign, 113).value
        mapping = {k.arg: ast.unparse(k.value) for k in create.keywords}
        self.assertNotIn("tlut", mapping)
        for key in values:
            self.assertEqual(mapping[key], "args." + key)
        branch = node(98, "lib/codebook/bitshift.py", ast.If, 102)
        self.assertEqual(ast.unparse(branch.test), "decode_mode == 'lut'")
        self.assertEqual(ast.unparse(branch.body[0].test), "tlut is None")
        self.assertEqual(ast.unparse(branch.body[0].body[0]), "assert tlut_bits == L")
        self.assertNotEqual(values["tlut_bits"], values["L"])

    def test_099_feedback_sign(self):
        entry = "gptq_pb/gptq.py"
        error = node(99, entry, ast.Assign, 161)
        self.assertEqual(ast.unparse(error), "err1 = (w - q) / d")
        for line, dst in ((162, "W1[:, i:]"), (168, "W[:, col_ed:]")):
            update = node(99, entry, ast.AugAssign, line)
            self.assertIsInstance(update.op, ast.Sub)
            self.assertEqual(ast.unparse(update.target), dst)

    def test_099_qat_scale_and_export(self):
        entry = "quant/outlier_quantizer.py"
        branch = node(99, entry, ast.If, 90)
        self.assertEqual(ast.unparse(branch.test), "self.training")
        self.assertEqual(ast.unparse(branch.body[0].value),
                         "self.weight[~self.outlier_mask].abs().mean(-1).view(-1, 1).detach()")
        export = node(99, entry, ast.FunctionDef, 108)
        self.assertEqual(export.name, "to_regular_linear")
        self.assertEqual(len(calls(export, "nn.Linear")), 1)
        self.assertEqual(ast.unparse(export.body[2]), "linear.weight.data = w")


    def test_126_full_calibration_before_prefix(self):
        path = "quantize/quantizer.py"
        fit = node(126, path, ast.Expr, 172)
        self.assertEqual(ast.unparse(fit), "self.per_token_dynamic_calibration(x)")
        branch = node(126, path, ast.If, 183)
        self.assertEqual(ast.unparse(branch.test), "quant_rate < 0.99")
        self.assertLess(fit.lineno, branch.lineno)
        prefix, = calls(branch.body[2], "self.fake_quant")
        self.assertEqual(ast.unparse(prefix.args[0]), "x[..., :quant_dim_size]")
        self.assertEqual(ast.unparse(branch.body[3].value), "x[..., quant_dim_size:]")

    def test_127_validation_mean_and_denominator(self):
        path = "soft_prompt_learning.py"
        loss = node(127, path, ast.Assign, 137)
        self.assertEqual(ast.unparse(loss.value), "loss.float().reshape(bs, -1).mean(dim=-1) * seqlen")
        ppl = node(127, path, ast.Assign, 144)
        self.assertEqual(ast.unparse(ppl.value), "torch.exp(nlls.sum() / (nlls.numel() * seqlen))")

    def test_128_outlier_replacement(self):
        entry = "spqr_engine.py"
        codes = node(128, entry, ast.Assign, 223)
        self.assertEqual(ast.unparse(codes.value.args[0]),
                         "(weight[:, column_index] * (1 - is_outlier)).unsqueeze(1)")
        replace = node(128, entry, ast.Assign, 232)
        self.assertEqual(ast.unparse(replace.value.right), "weight[:, column_index] * is_outlier")
        decode = node(128, "quant_groups.py", ast.Return, 16)
        self.assertEqual(ast.unparse(decode.value), "scale * (x - zero)")

    def test_143_saliency_input_and_prefixes(self):
        fit = node(143, "bigptq.py", ast.Assign, 96)
        self.assertEqual(ast.literal_eval(fit.value.args[-1]), 50)
        score = node(143, "utils/structure.py", ast.Assign, 8)
        self.assertEqual(ast.unparse(score.value), "tmp ** 2 / torch.diag(H).reshape((1, -1)) ** 2")
        search = node(143, "utils/structure.py", ast.Assign, 9)
        self.assertEqual(ast.unparse(search.value.args[0]), "target_weights")
        prefix = node(143, "utils/autosearch.py", ast.For, 24)
        self.assertEqual(ast.unparse(prefix.iter), "range(1, up_lim)")

    def test_144_ssqr_and_hptq_budgets(self):
        path = "quantization/gptq_core.py"
        test = node(144, path, ast.Assign, 386)
        self.assertEqual(ast.unparse(test.value), "outlier_count <= quant_outlier_percentage * n_in_features")
        correction = node(144, path, ast.Assign, 380)
        self.assertIsInstance(correction.value.op, ast.Sub)
        self.assertEqual(ast.unparse(correction.value.right), "w_vec_dq")
        bound = node(144, path, ast.AnnAssign, 213)
        self.assertEqual(ast.unparse(bound.value), "torch.linalg.vector_norm(weight).item() * weight.numel() ** (-0.5)")
        cost = node(144, path, ast.AnnAssign, 241)
        self.assertEqual(ast.unparse(cost.value), "get_huffman_bits(qweight)")


    def test_159_router_inputs_and_supplied_labels(self):
        launcher = "_3_train_router_MSE.sh"
        self.assertIn("python 6_train_BERT_likelihood_MSE.py", read(159, launcher))
        root = HERE.parent / rows[159]["checkout"]
        self.assertFalse((root / "6_train_BERT_likelihood_MSE.py").exists())
        target = node(159, "3_train_BERT_likelihood_MSE.py", ast.Assign, 40)
        self.assertEqual(ast.literal_eval(target.value.slice), "likelihood")
        sets_path = "codes/llama_layer_list_6_advanced_tasks.csv"
        labels_path = "result/9_llama/data/6_adavanced_tasks/all_log.csv"
        for name in (sets_path, labels_path):
            git = ["git", "-C", str(root)]
            expected = subprocess.check_output(git + ["rev-parse", rows[159]["revision"] + ":" + name])
            actual = subprocess.check_output(git + ["hash-object", "--no-filters", name])
            self.assertEqual(actual, expected, name)
        with (root / sets_path).open(encoding="utf-8-sig", newline="") as f:
            sets = {int(r["idx"]): sorted(json.loads(r["Set"])) for r in csv.DictReader(f)}
        self.assertEqual(list(sets), list(range(10)))
        self.assertTrue(all(len(set(indices)) == 7 for indices in sets.values()))
        mismatches = []
        total = 0
        with (root / labels_path).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for total, row in enumerate(reader, 1):
                winner = int(row["max_idx"])
                scores = json.loads(row["likelihood"])
                self.assertEqual(len(scores), 10)
                self.assertEqual(sorted(json.loads(row["max_set"])), sets[winner])
                if scores[winner] != max(scores):
                    mismatches.append((reader.line_num, winner, scores.index(max(scores))))
        self.assertEqual(total, 132314)
        self.assertEqual(mismatches, [(121006, 4, 5), (150350, 4, 5)])


    def test_160_termination_precedes_projection(self):
        path = "True_GEM/Glue_prune_oneshot.py"
        termination = node(160, path, ast.If, 716)
        self.assertEqual(ast.unparse(termination.test), "completed_steps >= args.max_train_steps")
        self.assertIsInstance(termination.body[0], ast.Break)
        for line, method in [(719, "mask.apply_freeze_mask"), (721, "mask.apply_mask")]:
            branch = node(160, path, ast.If, line)
            self.assertTrue(calls(branch, method))
            self.assertEqual(branch.col_offset, termination.col_offset)
            self.assertGreater(branch.lineno, termination.lineno)
        threshold = node(160, "True_GEM/sparse/sparse_core.py", ast.Assign, 233)
        compare, = [v for v in ast.walk(threshold) if isinstance(v, ast.Compare)]
        self.assertIsInstance(compare.ops[0], ast.Gt)

    def test_171_prompt_only_history(self):
        path = "Decentralized_FM_alpha/modules/hf_opt_dropkv.py"
        branch = node(171, path, ast.If, 303)
        self.assertEqual(ast.unparse(branch.test), "tgt_len != 1")
        threshold = node(171, path, ast.Assign, 314)
        loop = node(171, path, ast.For, 319)
        self.assertLess(threshold.lineno, loop.lineno)
        self.assertEqual(ast.unparse(loop.iter), "range(self.start_compress_length, src_len, 1)")
        score = node(171, path, ast.Assign, 322)
        self.assertIn(" > mean_score", ast.unparse(score))
        self.assertEqual(ast.unparse(node(171, path, ast.Return, 408).value.elts[-1]), "past_key_value")

    def test_175_mixtral_recipe_interfaces(self):
        base = "code/fake_quant/"
        main = ast.parse(read(175, base+"main.py"))
        self.assertEqual(len(calls(main, "rotation_utils.fuse_layer_norms")), 1)
        self.assertNotIn("fuse_layer_norms", read(175, base+"rotation_utils.py"))
        self.assertNotIn("llmqat_calib", read(175, base+"utils.py"))
        condition = node(175, base+"gptq_utils_moe.py", ast.If, 215)
        self.assertEqual(ast.unparse(condition.test), "args.llmqat_calib")
        arg = node(175, base+"gptq_utils_moe.py", ast.Assign, 44)
        self.assertEqual(ast.unparse(arg.value), "torch.sqrt(s)")
        root = HERE.parent / rows[175]["checkout"] / "code"
        self.assertFalse((root/"gen_data/EBSS_mixtral_8x7b.json").exists())
        with (root/"EBSS_data/EBSS_mixtral.jsonl").open(encoding="utf8") as f:
            fields = [list(json.loads(line)) for line in f]
        self.assertEqual(fields, [["text"]]*600)

    def test_176_bias_sign_and_bn(self):
        path = "quantization/quantizers/fp8_quantizer.py"
        bias = node(176, path, ast.Assign, 110)
        self.assertIsInstance(bias.value.left.op, ast.Add)
        self.assertEqual(ast.unparse(bias.value.left.right.func), "torch.log2")
        fix = node(176, "image_net.py", ast.Expr, 70)
        bn = node(176, "image_net.py", ast.If, 88)
        self.assertEqual(ast.unparse(fix.value), "model.fix_ranges()")
        self.assertLess(fix.lineno, bn.lineno)
        estimate, = calls(bn, "ReestimateBNStats")
        self.assertEqual(ast.unparse(estimate.keywords[0].value), "int(0.02 * len(dataloaders.train_loader))")

    def test_189_caller_and_fixed_checkpoint(self):
        self.assertEqual(node(189, "main.py", ast.ImportFrom, 25).module, "utils.adaquant")
        caller, = calls(node(189, "main.py", ast.Assign, 479), "optimize_layer")
        fn = node(189, "utils/adaquant.py", ast.FunctionDef, 93)
        self.assertEqual(fn.name, "optimize_layer")
        self.assertIsNone(fn.args.kwarg)
        formal = {p.arg for p in fn.args.args + fn.args.kwonlyargs}
        self.assertEqual({kw.arg for kw in caller.keywords}-formal, {"batch_size", "model_name"})
        script = read(189, "scripts/bias_tuning.sh").splitlines()
        self.assertIn("comp_0.13_loss", script[20])
        self.assertIn("--evaluate results/$workdir/$ckp_name ", script[23])

    def test_190_default_group_and_export_guard(self):
        base = "projects/cat-q/"
        self.assertIn("result_dir=configs/qwen3-4b", read(190, base+"task_list.conf"))
        config = read(190, base+"configs/qwen3-4b/config.yaml").splitlines()
        for setting in ("group_size: 128", "init_scale_from_raw_weights: true",
                        "shift_mu: true", "drop_quant_mu: true"):
            self.assertIn(setting, config)
        branch = node(190, base+"quantize/quantizer.py", ast.IfExp, 100)
        self.assertEqual(ast.unparse(branch.body), "grouped")
        self.assertEqual(ast.unparse(branch.orelse), "grouped - mean")
        guard = node(190, base+"quantize/ternary_export.py", ast.If, 81)
        self.assertEqual(ast.unparse(guard.test), "quantizer.shift_mu and (not quantizer.drop_quant_mu)")
        self.assertIsInstance(guard.body[0], ast.Raise)

    def test_191_cached_batch_and_loss(self):
        loader, = calls(node(191, "quant/REM_fast.py", ast.Assign, 99), "DataLoader")
        size, = [k.value for k in loader.keywords if k.arg == "batch_size"]
        self.assertEqual(ast.unparse(size), "max(self.data_loader.batch_size, 2)")
        penalty = node(191, "quant/loss.py", ast.If, 55)
        self.assertEqual(ast.unparse(penalty.test), "self.round_loss == 'relaxation'")
        self.assertEqual(ast.literal_eval(penalty.body[0].value), 0)
        saved = node(191, "quant/REM_fast.py", ast.Assign, 156)
        self.assertTrue(ast.unparse(saved.targets[0]).endswith(".quantized_weight"))
        self.assertIn("requires_grad=False", ast.unparse(saved.value))

    def test_192_rotation_steps_and_width(self):
        script = read(192, "scripts/10_optimize_rotation.sh")
        self.assertIn('--lr_scheduler_type "cosine"', script)
        self.assertIn("--max_steps 100", script)
        cond = node(192, "train_utils/main.py", ast.If, 36)
        self.assertEqual(ast.unparse(cond.test), "args.w_bits < 16")
        self.assertTrue(calls(cond, "rtn_utils.rtn_fwrd"))
        loop = node(192, "train_utils/optimizer.py", ast.For, 36)
        self.assertEqual(ast.unparse(loop.iter), "range(5)")
        cap = node(192, "train_utils/optimizer.py", ast.Assign, 166)
        self.assertEqual(ast.unparse(cap.value), "min(t, lr)")

    def test_207_cutoff_and_inactive_switch(self):
        base = "vllm/vllm/"
        fn = node(207, base+"model_executor/layers/linear.py", ast.FunctionDef, 262)
        self.assertEqual(ast.literal_eval(fn.body[0].value), 1.8192)
        sched = ast.parse(read(207, base+"v1/core/sched/scheduler.py"))
        self.assertFalse(calls(sched, "NestedFPGlobalState.set_modes"))
        self.assertTrue(calls(sched, "NestedFPGlobalState.get_fp8_mode"))

    def test_211_guanaco_supervision(self):
        branch = node(211, "qlora.py", ast.If, 621)
        formatter, = [t for t in ast.walk(branch.body[0]) if isinstance(t, ast.Lambda)]
        self.assertEqual(ast.unparse(formatter.body), "{'input': '', 'output': x['text']}")
        entry = node(211, "qlora.py", ast.Assign, 803)
        self.assertEqual(ast.unparse(entry.value), "trainer.train()")

    def test_216_epmq_default_calibration(self):
        from collections import Counter
        src = "LLM/llm_quant_export.py"
        tasks = ast.literal_eval(node(216, src, ast.Assign, 36).value)
        prompts = ast.literal_eval(node(216, src, ast.Assign, 37).value)
        items = [q for task in tasks for q in prompts[task]]
        self.assertEqual(len(set(items)), 12)
        loop = node(216, src, ast.While, 167)
        self.assertEqual(ast.unparse(loop.body[0]), "texts.extend(texts)")
        script = read(216, "LLM/scripts/run_llm_quant_eval.sh")
        self.assertNotIn("--calibration_file", script)
        self.assertIn("N_CALIBRATIONS=(256)", read(216, "LLM/scripts/experiment_registry_llm.sh"))
        while len(items) < 256:
            items.extend(items)
        self.assertEqual(Counter(Counter(items[:256]).values()), {21: 8, 22: 4})
        fn, = calls(node(216, src, ast.For, 294), "collect_epmq_terms")
        self.assertEqual(ast.unparse(fn.args[3]), "batches")

    def test_218_energy_and_count_fields(self):
        settings = json.loads(read(218, "configs/gpu.json"))
        self.assertTrue(settings["strict_threshold"])
        self.assertEqual(settings["max_bases"].bit_length(), 5)
        size = node(218, "squant/codec.py", ast.Return, 30)
        self.assertEqual(ast.unparse(size.value), "self.config.max_bases.bit_length()")
        threshold = node(218, "squant/codec.py", ast.If, 171)
        self.assertIsInstance(threshold.body[0], ast.Raise)
        rounding = node(218, "squant/codec.py", ast.Assign, 184)
        self.assertTrue(calls(rounding, "np.rint"))
        self.assertLess(threshold.lineno, rounding.lineno)

    def test_224_zero_guard_and_reference_batch(self):
        gate = node(224, "trueobs.py", ast.AugAssign, 136)
        self.assertEqual(ast.unparse(gate), "sel &= w[rangecount, j] != 0")
        setup = node(224, "main_trueobs.py", ast.Expr, 176)
        self.assertEqual(ast.unparse(setup), "run(modeld, next(iter(dataloader)))")

    def test_258_kivi_dense_value_branch(self):
        name = "models/llama_kivi.py"
        branch = node(258, name, ast.If, 379)
        self.assertFalse(calls(branch.body[0], "repeat_kv"))
        self.assertTrue(calls(branch.orelse[-1], "repeat_kv"))
        self.assertEqual(ast.literal_eval(node(258, "example.py", ast.Assign, 19).value), 32)

    def test_259_polar_model_choices(self):
        for path, line in [("test4long.py", 43), ("test4gsm8k.py", 147)]:
            binding = node(259, path, ast.Assign, line)
            self.assertTrue(calls(binding, "AutoModelForCausalLM.from_pretrained"))
        angle = node(259, "models/modeling_llama_polar.py", ast.Assign, 144)
        self.assertEqual(ast.unparse(angle.value), "torch.where(phi < 0, phi + 2 * torch.math.pi, phi)")

    def test_261_prefixkv_released_ratios(self):
        ratios = json.loads(read(261, "confs/prefixkv_llava-v1.5-7b_0.5.json"))
        self.assertEqual(len(ratios), 32)
        self.assertEqual(sum(round(1000*r) for r in ratios), 15972)
        self.assertAlmostEqual(sum(ratios)/32, 0.49905054471767907)
        self.assertIn(".round()", ast.unparse(node(261, "prefixkv.py", ast.Assign, 122)))

    def test_262_kvzip_cutoff(self):
        comparison = node(262, "attention/score.py", ast.Compare, 97)
        self.assertEqual(ast.unparse(comparison), "score > thres")
        self.assertEqual(ast.unparse(node(262, "attention/score.py", ast.Assign, 95).value),
                         "max(int(len(score_sort) * ratio) - 1, 0)")

    def test_265_pariskv_qwen(self):
        cfg = json.loads(read(265, "config/Qwen3-8B.json"))["PolarANN"]
        self.assertNotIn("enable_offload", cfg)
        self.assertIn('polar_config.get("enable_offload", False)', read(265, "model_hub/qwen.py"))
        self.assertEqual(cfg["sink_size"] + cfg["local_size"] + 2*cfg["final_topk"], 4612)

    def test_268_rabitq_mass_condition(self):
        cfg = json.loads(read(268, "benchmark/configs/configs_rabitq/rabitq_0.65.json"))
        self.assertEqual(cfg["selector"]["top_p"], 0.65)
        comp = node(268, "rabitqcache/pyimpl/rabitq.py", ast.Compare, 398)
        self.assertEqual(ast.unparse(comp), "cumsum_probs <= top_p")
        kernel = read(268, "RabitQCache-Efficiency/vllm/csrc/rabitq_int4_binary.cu")
        self.assertIn("if (aggregate_gt_pivot_1 >= p)", kernel)

    def test_270_xkv_hit_count_override(self):
        override = node(270, "efficiency/models/kv_cache.py", ast.Expr, 528)
        self.assertEqual(ast.unparse(override), "self.cnts.fill_(165)")

    def test_272_mustafar_threshold(self):
        path = "models/llama_mustafar_kernel.py"
        for line in (107, 146):
            comparison = node(272, path, ast.Compare, line)
            self.assertIsInstance(comparison.ops[0], ast.GtE)
        self.assertEqual(ast.literal_eval(node(272, "mem_spd_test.py", ast.Assign, 9).value), 32)

    def test_293_budget_parser_and_scale_position(self):
        arg = node(293, "scripts/evaluation.py", ast.Call, 27)
        self.assertEqual(ast.literal_eval(arg.args[0]), "--kv_budgets")
        self.assertEqual(next(k.value.id for k in arg.keywords if k.arg == "type"), "float")
        prefix = "pm_kvq/quantization/methods/pm_kvq/"
        fn = node(293, prefix + "smoothattention/apply_smoothattention.py", ast.FunctionDef, 33)
        self.assertEqual([a.arg for a in fn.args.args[:3]], ["model", "max_keys", "rep_scales"])
        for line in (22, 36):
            call = node(293, prefix + "apply_pmkvq.py", ast.Call, line)
            self.assertEqual(ast.unparse(call), "apply_smoothattention_rep(model, rep_scales)")

    def test_320_lutgemm_dispatch(self):
        driver = read(320, "tests/opt/fp16/int3_col_wise_matmul_fp16.cu")
        self.assertIn("num_groups, (float*)q_bias);", driver)
        src = read(320, "lutGEMM/src/kernels.cu").splitlines()
        self.assertIn("cudaMemset(output, 0,", src[65])
        self.assertIn("kernel::nqmv_bias", src[67])
        bias = read(320, "lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp").splitlines()
        self.assertEqual(bias[143].split()[-1], "0;")
        self.assertIn("_excute_nqmv_bias< 32*1>", bias[130])
        self.assertEqual(sum("[255]" in s for s in bias[74:92]), 8)

    def test_325_pmpd_training_interface(self):
        path = "pmpd/train/train_scheduler.py"
        fn = node(325, path, ast.FunctionDef, 566)
        invoke = node(325, path, ast.Call, 679)
        self.assertEqual(invoke.func.id, fn.name)
        self.assertFalse(invoke.keywords or fn.args.defaults)
        self.assertEqual([a.arg for a in fn.args.args[len(invoke.args):]], ["all_layers"])
        model = "pmpd/modules/model.py"
        self.assertEqual(ast.unparse(node(325, model, ast.Compare, 100)), "new_token > max_new_tokens")
        self.assertEqual(ast.unparse(node(325, model, ast.AugAssign, 118)), "precision_log[current_bit] += 1")

    def test_349_acbench_workflow(self):
        entry = "acbench/node_eval.py"
        model = node(349, entry, ast.Call, 104)
        self.assertNotIn("quantization", {kw.arg for kw in model.keywords})
        self.assertEqual(node(349, entry, ast.Call, 187).func.id, "workflow_to_graph_list")
        self.assertIsInstance(node(349, entry, ast.If, 190).body[0], ast.Continue)
        for line in range(210, 213):
            scale = node(349, entry, ast.AugAssign, line)
            self.assertIsInstance(scale.op, ast.Div)
            self.assertEqual(ast.unparse(scale.value), "len(gold_plan)")
        scoring = "acbench/evaluator/graph_evaluator.py"
        self.assertEqual(ast.unparse(node(349, scoring, ast.Call, 178)), "np.ones(len_pred)")
        self.assertEqual(ast.unparse(node(349, scoring, ast.Assign, 185).value), "int(max(dp))")


if __name__ == "__main__":
    unittest.main(verbosity=2)
