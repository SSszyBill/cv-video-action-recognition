import pytest

from actionrec.config import RunConfig, load_experiment


def write(tmp_path, text):
    p = tmp_path / "exp.toml"
    p.write_text(text)
    return p


def test_grid_expands_cartesian_product(tmp_path):
    p = write(tmp_path, 'seeds = [0]\n[grid]\nsampler = ["uniform", "tsn"]\nnum_frames = [1, 2, 4]\n')
    cfgs = load_experiment(p)
    assert len(cfgs) == 6
    assert {(c.sampler, c.num_frames) for c in cfgs} == {(s, n) for s in ("uniform", "tsn") for n in (1, 2, 4)}
    assert all(c.experiment == "exp" for c in cfgs)


def test_nested_fusion_args_and_overrides(tmp_path):
    p = write(tmp_path, '[fusion_args]\nlayers = 2\n[grid]\n"fusion_args.heads" = [4, 8]\nnum_frames = [4, 8]\n')
    cfgs = load_experiment(p, ["num_frames=16", "lr=0.5", "fusion_args.dropout=0.1"])
    # 覆盖 grid 里的键后该键不再展开
    assert len(cfgs) == 2
    assert all(c.num_frames == 16 and c.lr == 0.5 for c in cfgs)
    assert {c.fusion_args["heads"] for c in cfgs} == {4, 8}
    assert all(c.fusion_args["layers"] == 2 and c.fusion_args["dropout"] == 0.1 for c in cfgs)


def test_string_override_without_quotes():
    (cfg,) = load_experiment(None, ["sampler=tsn"])
    assert cfg.sampler == "tsn"


def test_unknown_key_rejected(tmp_path):
    with pytest.raises(KeyError):
        load_experiment(write(tmp_path, "num_frame = 8\n"))


def test_run_id_depends_on_result_fields_only():
    a = RunConfig(results_dir="x", device="cpu")
    b = RunConfig(results_dir="y", device="mps")
    assert a.run_id(0) == b.run_id(0)
    assert a.run_id(0) != RunConfig(lr=0.5).run_id(0)
    assert a.run_id(0) != a.run_id(1)


def test_zero_shot_ignores_training_fields():
    a = RunConfig(mode="zero_shot", lr=0.1, seeds=[0, 1, 2])
    b = RunConfig(mode="zero_shot", lr=0.5)
    assert a.run_id(0) == b.run_id(0)
    assert a.seeds == [0]


def test_invalid_values():
    with pytest.raises(ValueError):
        RunConfig(mode="finetune")
    with pytest.raises(ValueError):
        RunConfig(pool=8, num_frames=16)
