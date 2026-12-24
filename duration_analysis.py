import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Загрузка
df = pd.read_csv("students.csv", encoding="utf-8-sig")
df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_convert("Europe/Moscow")
df = df.sort_values(["ProcessInstanceId", "EventIndex"]).reset_index(drop=True)

CUTOFF = pd.Timestamp("2026-07-01 00:00:00", tz="Europe/Moscow")

# Пары создание -> закрытие по TaskId
created = df[df.EventType == "task_created"][
    ["ProcessInstanceId", "TaskId", "ActivityName", "RequestType", "Timestamp"]
].rename(columns={"Timestamp": "ts_created"})

completed = df[df.EventType == "task_completed"][
    ["TaskId", "Timestamp", "Result", "Role", "UserId"]
].rename(columns={"Timestamp": "ts_completed"})

tasks = created.merge(completed, on="TaskId", how="left")

assert tasks["TaskId"].is_unique, "Дубли TaskId — проверьте журнал"

tasks["dur_cal_h"] = (tasks["ts_completed"] - tasks["ts_created"]).dt.total_seconds() / 3600
tasks["is_open"] = tasks["ts_completed"].isna()

# Рабочая длительность: пн-пт 09:00-18:00
def working_hours_between(start, end, work_start=9, work_end=18):
    if pd.isna(end) or end <= start:
        return np.nan
    total = pd.Timedelta(0)
    cur = start
    while cur < end:
        day_start = cur.normalize() + pd.Timedelta(hours=work_start)
        day_end   = cur.normalize() + pd.Timedelta(hours=work_end)
        if cur.weekday() < 5:
            seg_start = max(cur, day_start)
            seg_end   = min(end, day_end)
            if seg_end > seg_start:
                total += seg_end - seg_start
        cur = cur.normalize() + pd.Timedelta(days=1)
    return total.total_seconds() / 3600

tasks["dur_work_h"] = [
    working_hours_between(s, e)
    for s, e in zip(tasks["ts_created"], tasks["ts_completed"])
]

tasks["lower_bound_h"] = np.where(
    tasks["is_open"],
    [working_hours_between(s, CUTOFF) if pd.notna(s) else np.nan
     for s in tasks["ts_created"]],
    np.nan
)

# Пороги по группам ActivityName x RequestType
closed = tasks[~tasks["is_open"]].copy()
closed["dur_work_h"] = closed["dur_work_h"].astype(float)

summary = closed.groupby(["ActivityName", "RequestType"])["dur_work_h"].agg(
    median="median",
    p95=lambda s: s.quantile(0.95),
    p99=lambda s: s.quantile(0.99),
    max="max",
).reset_index()

closed = closed.merge(
    summary[["ActivityName", "RequestType", "median", "p95", "p99"]],
    on=["ActivityName", "RequestType"], how="left"
)

closed["is_outlier_p99"] = closed["dur_work_h"] > closed["p99"]
closed["ratio_to_median"] = closed["dur_work_h"] / closed["median"]

# Открытые задания: нижняя граница vs p99
open_tasks = tasks[tasks["is_open"]].merge(
    summary[["ActivityName", "RequestType", "median", "p99"]],
    on=["ActivityName", "RequestType"], how="left"
)
open_tasks["is_suspicious_open"] = open_tasks["lower_bound_h"] > open_tasks["p99"]

# Кандидаты -> anomalies_duration.csv
cand = closed[closed["is_outlier_p99"]].copy()
cand["AnomalyType"] = "Нетипично высокая длительность"
cand["Explanation"] = cand.apply(
    lambda r: (
        f"{r['ActivityName']} ({r['RequestType']}): рабочая длительность {r['dur_work_h']:.1f} ч "
        f"выше 99-го перцентиля группы ({r['p99']:.1f} ч); "
        f"медиана {r['median']:.1f} ч, превышение в {r['ratio_to_median']:.1f} раз"
    ), axis=1
)
out_closed = cand[["ProcessInstanceId", "AnomalyType", "Explanation"]]

cand_open = open_tasks[open_tasks["is_suspicious_open"]].copy()
cand_open["AnomalyType"] = "Нетипично высокая длительность (открытое задание)"
cand_open["Explanation"] = cand_open.apply(
    lambda r: (
        f"{r['ActivityName']} ({r['RequestType']}): задание открыто с {r['ts_created']:%d.%m.%Y}, "
        f"на срезе 01.07 нижняя граница {r['lower_bound_h']:.1f} раб. ч > 99-го перцентиля "
        f"{r['p99']:.1f} ч; закрытия нет"
    ), axis=1
)
out_open = cand_open[["ProcessInstanceId", "AnomalyType", "Explanation"]]

result = pd.concat([out_closed, out_open], ignore_index=True).drop_duplicates()
result.to_csv("anomalies_duration.csv", index=False, encoding="utf-8")

# Диагностика и визуализация
print("\nСводка по группам:")
print(summary.sort_values(["ActivityName", "RequestType"]).to_string(index=False))

print(f"\nКандидатов (закрытые): {len(out_closed)}")
print(f"Кандидатов (открытые): {len(out_open)}")

fig, ax = plt.subplots(figsize=(14, 6))
closed.boxplot(column="dur_work_h", by=["ActivityName", "RequestType"], ax=ax, rot=45)
ax.set_ylabel("Рабочие часы")
ax.set_title("Рабочая длительность заданий по активностям и типам заявок")
plt.suptitle("")
plt.tight_layout()
plt.savefig("duration_boxplot.png", dpi=150)

summary.to_csv("duration_summary.csv", index=False, encoding="utf-8")
