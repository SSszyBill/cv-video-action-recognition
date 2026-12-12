"""端到端：配置 -> 训练/零样本 -> 运行记录 -> 汇总 -> 逐视频预测。"""

from actionrec import run
from actionrec.engine.records import load_predictions, load_records
from actionrec.eval.summarize import render


def test_end_to_end(synthetic, tmp_path):
    cfg = tmp_path / "toy.toml"
    cfg.write_text(
        f'backbone = "fake"\nfeatures_root = "{synthetic["features_root"]}"\nmanifest = "{synthetic["manifest"]}"\n'
        f'results_dir = "{tmp_path / "results"}"\ndevice = "cpu"\nepochs = 5\nlr = 0.1\nseeds = [0, 1]\n'
        '[grid]\nmode = ["train", "zero_shot"]\nnum_frames = [2, 4]\n'
    )
    run.main([str(cfg)])
    records = load_records(tmp_path / "results")
    assert len(records) == 2 * 2 + 2  # 训练 2 档帧数 x 2 种子 + 零样本 2 档帧数
    assert all(r["experiment"] == "toy" for r in records)
    # 合成数据的类别信号很强，两种方法都应接近满分
    assert min(r["metrics"]["top1"] for r in records) > 80

    preds = load_predictions(records[0], synthetic["manifest"])
    assert len(preds) == 9 and set(preds[0]) >= {"video_id", "label_name", "pred_name", "correct", "confidence"}

    text = render(tmp_path / "results")
    assert "## toy" in text and "method × 帧数" in text

    # --resume 跳过已有记录
    run.main([str(cfg), "--resume"])
    assert len(load_records(tmp_path / "results")) == 6
