"""Apply the same action statistics to the scored new two-view checkpoint."""
import json
import sys
from pathlib import Path
from audit_drawer import inspect_isaac,inspect_libero,stats,write_csv


def compare(prior,run):
    out=run/"audit"
    out.mkdir(exist_ok=True)
    ref=json.loads((out/"drawer_action_audit.json").read_text())
    assert Path(ref["policy_source"]).resolve()==prior.resolve()
    cases,steps=inspect_isaac(run)
    assert len(cases)==8
    lib,eps=inspect_libero(run)
    write_csv(out/"two_view_isaac_predictions.csv",steps)
    write_csv(out/"two_view_libero_episode_counts.csv",eps)
    pooled=stats([r["prediction"] for r in steps])
    (out/"two_view_policy.json").write_text(json.dumps(dict(isaac=cases,isaac_pooled=pooled,libero=lib),indent=2)+"\n")
    text=["按全部模型输出计数，每张表中的一次预测计一票。TCP 主轴取平移绝对分量最大的唯一轴。","",
          "| 来源 | 预测数 | TCP +Y 或 +Z 占主导 | 要求完全开爪 |",
          "|---|---:|---:|---:|"]
    for name,group in (("三图 LIBERO",ref["libero"]["all"]),("双图 LIBERO",lib["all"]),
                     ("三图 Isaac",ref["isaac_pooled"]),("双图 Isaac",pooled)):
        axes=group["dominant_translation"]; n=group["n"]
        text.append(f"| {name} | {n:,} | {(axes.get('+Y',0)+axes.get('+Z',0))/n:.2%} | {group['grip_open']/n:.2%} |")
    text+=["","[训练数据与上一轮关抽屉案例核查](audit/DRAWER_AUDIT.md)。"]
    (out/"paired_policy.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    compare(*map(Path,sys.argv[1:]))
