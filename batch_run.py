"""
批量体检：一次跑30家公司，用来校准阈值。

用法：python batch_run.py
  - 联网的公司之间会自动停2秒，避免被接口限流；已缓存的公司很快。
  - 跑完生成 batch_result.csv（每家公司最新一年的6个指标值和灯色）。
  - 并在屏幕上打印每个指标的分位数分布，用来判断阈值合不合理。
  - 中途断网、某家公司失败都不会中断，失败原因记在 batch_result.csv 的“备注”里。
"""
import time

import numpy as np
import pandas as pd

import stage2_health_check as hc

# 代码: (名称, 行业)。覆盖消费、制造、医药、地产、科技5类，每类约6家。
COMPANIES = {
    # 消费
    "600519": ("贵州茅台", "消费"), "000858": ("五粮液", "消费"),
    "000333": ("美的集团", "消费"), "000651": ("格力电器", "消费"),
    "600887": ("伊利股份", "消费"), "603288": ("海天味业", "消费"),
    # 制造
    "600031": ("三一重工", "制造"), "000425": ("徐工机械", "制造"),
    "002475": ("立讯精密", "制造"), "600585": ("海螺水泥", "制造"),
    "600309": ("万华化学", "制造"), "300750": ("宁德时代", "制造"),
    # 医药
    "600276": ("恒瑞医药", "医药"), "300760": ("迈瑞医疗", "医药"),
    "000538": ("云南白药", "医药"), "600436": ("片仔癀", "医药"),
    "300015": ("爱尔眼科", "医药"), "002007": ("华兰生物", "医药"),
    # 地产
    "000002": ("万科A", "地产"), "600048": ("保利发展", "地产"),
    "001979": ("招商蛇口", "地产"), "600383": ("金地集团", "地产"),
    "600325": ("华发股份", "地产"),
    # 科技
    "002415": ("海康威视", "科技"), "000063": ("中兴通讯", "科技"),
    "002230": ("科大讯飞", "科技"), "600588": ("用友网络", "科技"),
    "603501": ("韦尔股份", "科技"), "000725": ("京东方A", "科技"),
}


def main():
    na = {r["name"]: r.get("na_industries", []) for r in hc.load_rules().values()}
    na = {k: v for k, v in na.items() if v}
    print("规则检查：以下指标对这些行业不适用 ->", na if na else "无（说明程序文件不是最新版！）")
    rows = []
    for code, (name, industry) in COMPANIES.items():
        row = {"代码": code, "名称": name, "行业": industry, "备注": ""}
        try:
            cached = hc.is_cached(hc.to_em_symbol(code))
            _, ind, results = hc.run(code, quiet=True, industry=industry)
            row["最新年报"] = ind.index[-1]
            for r in results:
                row[r["name"]] = r["value"]
                row[r["name"] + "_灯"] = r["light"]
            if not cached:
                time.sleep(2)
        except hc.FinancialCompanyError as e:
            row["备注"] = "金融类，已跳过"
        except Exception as e:
            row["备注"] = f"失败：{e}"
            print("跳过", code, name, e)
        rows.append(row)
        print("完成", code, name, row["备注"])

    df = pd.DataFrame(rows)
    df.to_csv("batch_result.csv", index=False, encoding="utf-8-sig")
    print(f"\n已保存 batch_result.csv，共 {len(df)} 家，成功 {(df['备注'] == '').sum()} 家")

    # 分位数分布：校准阈值就看这张表
    names = [r["name"] for r in hc.load_rules().values()]
    num = df[[n for n in names if n in df.columns]].replace([np.inf, -np.inf], np.nan)
    print("\n各指标分布（最新一年）：")
    print(num.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(2).T.to_string())

    # 分行业看中位数：不同行业的“正常水平”本来就不一样
    by_ind = pd.concat([df["行业"], num], axis=1).groupby("行业").median().round(2)
    print("\n分行业中位数（最新一年）：")
    print(by_ind.to_string())

    # 每家公司的灯色汇总
    light_cols = [c for c in df.columns if c.endswith("_灯")]
    if light_cols:
        df["红灯数"] = (df[light_cols] == hc.RED).sum(axis=1)
        df["黄灯数"] = (df[light_cols] == hc.YELLOW).sum(axis=1)
        print("\n红灯/黄灯数量：")
        print(df[["代码", "名称", "行业", "红灯数", "黄灯数", "备注"]].to_string(index=False))


if __name__ == "__main__":
    main()
