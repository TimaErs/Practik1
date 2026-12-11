#!/usr/bin/env python3
"""Reproducible rule-based analysis of the procurement event log.

Run from the folder containing the CSV:
    python analysis.py --input students.csv --output anomalies.csv

The script uses only pandas plus the Python standard library. It writes one row
per process and anomaly type; review-only candidates are explicitly labelled.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

CUTOFF = pd.Timestamp("2026-07-01T00:00:00+03:00")
WORK_START_HOUR = 9
WORK_END_HOUR = 18

EXPECTED_ROLE = {
    "Проверка заявки": "specialist",
    "Согласование руководителем": "manager",
    "Согласование бюджета": "finance",
    "Проверка договора": "legal",
    "Исполнение заявки": "procurement",
    "Доработка заявки": "requester",
    "Внеплановая проверка": "auditor",
}


def scheduled_work_hours(start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Elapsed time intersecting Mon-Fri, 09:00-18:00 in the timestamp's zone.

    This is scheduled-business-time elapsed, not measured employee effort.
    Holidays and lunch breaks are not modelled because the data description
    does not supply them.
    """
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if end <= start:
        return 0.0

    # Keep the displayed local clock when dropping the fixed +03:00 offset.
    if start.tzinfo is not None:
        start = start.tz_localize(None)
    if end.tzinfo is not None:
        end = end.tz_localize(None)

    total_seconds = 0.0
    day = start.date()
    last_day = end.date()
    while day <= last_day:
        if day.weekday() < 5:
            day_start = pd.Timestamp(day) + pd.Timedelta(hours=WORK_START_HOUR)
            day_end = pd.Timestamp(day) + pd.Timedelta(hours=WORK_END_HOUR)
            left = max(start, day_start)
            right = min(end, day_end)
            if right > left:
                total_seconds += (right - left).total_seconds()
        day += pd.Timedelta(days=1)
    return total_seconds / 3600.0


def iso(ts: Any) -> str:
    return pd.Timestamp(ts).isoformat(timespec="seconds")


def elapsed_calendar_hours(start: pd.Timestamp, end: pd.Timestamp) -> float:
    return (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 3600.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to students.csv")
    parser.add_argument("--output", default="anomalies.csv", help="Output CSV path")
    args = parser.parse_args()

    source = Path(args.input)
    if not source.exists():
        raise SystemExit(f"Input file not found: {source}")

    df = pd.read_csv(source, encoding="utf-8-sig")
    required = {
        "ProcessInstanceId", "EventId", "EventIndex", "EventType",
        "ActivityName", "TaskId", "Timestamp", "UserId", "Role",
        "Result", "RequestType", "Amount",
    }
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Required columns are missing: {sorted(missing)}")

    df["ts"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values(["ProcessInstanceId", "EventIndex"]).reset_index(drop=True)

    anomalies: list[dict[str, str]] = []

    def add(pid: str, kind: str, explanation: str) -> None:
        anomalies.append({
            "ProcessInstanceId": str(pid),
            "AnomalyType": kind,
            "Explanation": explanation,
        })

    # 1) Events beyond the stated observation cut are a source/scope issue.
    post_cut = df[df["ts"] >= CUTOFF]
    for pid, group in post_cut.groupby("ProcessInstanceId", sort=True):
        first = group.sort_values("EventIndex").iloc[0]
        add(
            pid,
            "Событие после среза",
            f"EventIndex {int(first.EventIndex)} ({first.EventType}, «{first.ActivityName}») имеет Timestamp={iso(first.ts)}, "
            f"то есть позже заявленного среза {iso(CUTOFF)}; в этом процессе {len(group)} записей после среза. "
            "Это противоречит описанию выгрузки и требует сверки с источником.",
        )

    # All workflow and duration checks below use only events known by the cut.
    in_scope = df[df["ts"] < CUTOFF].copy()
    completed_tasks = in_scope[in_scope["EventType"] == "task_completed"].copy()
    created_tasks = in_scope[in_scope["EventType"] == "task_created"].copy()
    completed_processes = in_scope[in_scope["EventType"] == "process_completed"].copy()

    # Pair task starts and closes by TaskId, never by ActivityId.
    close_by_task = {
        str(row.TaskId): row
        for row in completed_tasks.itertuples(index=False)
        if pd.notna(row.TaskId)
    }
    duration_rows: list[dict[str, Any]] = []
    for task_id, starts in created_tasks.groupby("TaskId", sort=False):
        if pd.isna(task_id):
            continue
        start = starts.iloc[0]
        close = close_by_task.get(str(task_id))
        if close is None:
            continue
        if close.ts < start.ts:
            continue
        duration_rows.append({
            "pid": str(start.ProcessInstanceId),
            "task_id": str(task_id),
            "request_type": str(start.RequestType),
            "activity": str(start.ActivityName),
            "created": start.ts,
            "closed": close.ts,
            "create_index": int(start.EventIndex),
            "close_index": int(close.EventIndex),
            "calendar_hours": elapsed_calendar_hours(start.ts, close.ts),
            "work_hours": scheduled_work_hours(start.ts, close.ts),
        })
    duration_df = pd.DataFrame(duration_rows)

    # Conservative duration baseline by RequestType x ActivityName.
    # Only groups with >=30 completed tasks receive a numeric threshold.
    duration_baseline: dict[tuple[str, str], dict[str, float]] = {}
    if not duration_df.empty:
        for key, group in duration_df.groupby(["request_type", "activity"]):
            if len(group) >= 30:
                duration_baseline[key] = {
                    "n": float(len(group)),
                    "median": float(group["work_hours"].median()),
                    "p99": float(group["work_hours"].quantile(0.99)),
                }

    # 2) Successful completion without a completed manager approval.
    # 3) Mandatory-stage ordering: procurement cannot precede finance, and
    #    contract procurement cannot precede legal review.
    # 4) Repeated specialist review is expected only after manager return and
    #    requester rework; repeated ActivityId alone is not treated as a dupe.
    process_result = {
        str(row.ProcessInstanceId): str(row.Result)
        for row in completed_processes.itertuples(index=False)
    }

    for pid, group in in_scope.groupby("ProcessInstanceId", sort=True):
        pid = str(pid)
        group = group.sort_values("EventIndex")
        tasks = group[group["EventType"] == "task_completed"].sort_values("EventIndex")
        names = tasks["ActivityName"].tolist()
        result = process_result.get(pid)
        request_type = str(group.iloc[0]["RequestType"])

        if result == "fulfilled":
            if "Согласование руководителем" not in names:
                route = " → ".join(str(name) for name in names)
                add(
                    pid,
                    "Пропуск согласования руководителя",
                    f"Процесс завершён с Result=fulfilled, но среди закрытых заданий нет «Согласования руководителем». "
                    f"Зафиксированный маршрут: {route}. По бизнес-описанию руководитель — обязательный этап успешной заявки.",
                )

            execution = tasks[tasks["ActivityName"] == "Исполнение заявки"]
            if not execution.empty:
                exec_row = execution.iloc[0]
                violations: list[str] = []
                finance = tasks[tasks["ActivityName"] == "Согласование бюджета"]
                if finance.empty:
                    violations.append("согласование бюджета отсутствует")
                elif int(finance.iloc[0]["EventIndex"]) > int(exec_row["EventIndex"]):
                    violations.append(
                        f"бюджет закрыт {iso(finance.iloc[0]['ts'])} после исполнения {iso(exec_row['ts'])}"
                    )

                if request_type == "contract":
                    legal = tasks[tasks["ActivityName"] == "Проверка договора"]
                    if legal.empty:
                        violations.append("для contract отсутствует юридическая проверка")
                    elif int(legal.iloc[0]["EventIndex"]) > int(exec_row["EventIndex"]):
                        violations.append(
                            f"юридическая проверка закрыта {iso(legal.iloc[0]['ts'])} после исполнения {iso(exec_row['ts'])}"
                        )

                if violations:
                    add(
                        pid,
                        "Нарушен порядок обязательных этапов",
                        f"Процесс завершён с Result=fulfilled; «Исполнение заявки» закрыто {iso(exec_row['ts'])} "
                        f"(EventIndex {int(exec_row['EventIndex'])}), но {('; '.join(violations))}. "
                        "Это нарушение заданного порядка согласований, а не просто длинная пауза.",
                    )

            check_rows = tasks[tasks["ActivityName"] == "Проверка заявки"].sort_values("EventIndex")
            bad_pairs: list[tuple[int, int]] = []
            if len(check_rows) > 1:
                for i in range(1, len(check_rows)):
                    previous = check_rows.iloc[i - 1]
                    current = check_rows.iloc[i]
                    between = tasks[
                        (tasks["EventIndex"] > int(previous["EventIndex"]))
                        & (tasks["EventIndex"] < int(current["EventIndex"]))
                    ]
                    has_return = (
                        (between["ActivityName"] == "Согласование руководителем")
                        & (between["Result"] == "return")
                    ).any()
                    has_rework = (between["ActivityName"] == "Доработка заявки").any()
                    if not (has_return and has_rework):
                        bad_pairs.append((int(previous["EventIndex"]), int(current["EventIndex"])))

            if bad_pairs:
                pairs = ", ".join(f"{left}→{right}" for left, right in bad_pairs)
                add(
                    pid,
                    "Повторная проверка без возврата",
                    f"Выполнены несколько отдельных заданий «Проверка заявки»; пары EventIndex {pairs} идут без "
                    "промежуточных «Согласование руководителем: return» и «Доработка заявки». Повторная проверка "
                    "ожидается после возврата; причина дополнительного задания в журнале не отражена.",
                )

    # 5) Actual executor role against the role expected for the activity.
    for row in completed_tasks.itertuples(index=False):
        expected = EXPECTED_ROLE.get(str(row.ActivityName))
        actual = None if pd.isna(row.Role) else str(row.Role)
        if expected is not None and actual != expected:
            add(
                row.ProcessInstanceId,
                "Несоответствие роли исполнителя",
                f"EventIndex {int(row.EventIndex)}: задание «{row.ActivityName}» завершено с Role={actual!r}, "
                f"тогда как по описанию для этого этапа ожидается Role={expected!r}; Result={row.Result}, "
                f"UserId={row.UserId}. Проверьте назначение/делегирование: событие само по себе не подтверждает "
                "решение ожидаемой роли.",
            )

    # 6) Very long completed tasks: >3 x same-type/stage Q99 of scheduled hours.
    for row in duration_df.itertuples(index=False):
        key = (row.request_type, row.activity)
        baseline = duration_baseline.get(key)
        if baseline is None:
            continue
        threshold = 3.0 * baseline["p99"]
        if row.work_hours > threshold:
            add(
                row.pid,
                "Крайне длительная задача",
                f"«{row.activity}» (TaskId={row.task_id}) создано {iso(row.created)} и закрыто {iso(row.closed)}: "
                f"{row.calendar_hours:.1f} календарных ч, {row.work_hours:.1f} ч в графике Пн–Пт 09:00–18:00. "
                f"Для типа {row.request_type} и этого этапа Q99={baseline['p99']:.2f} ч; порог 3×Q99="
                f"{threshold:.2f} ч. Это длительность задания с ожиданием, не оценка фактического труда; "
                "нужна проверка причины задержки.",
            )

    # 7) Open tasks as of the declared cut. An open state alone is not flagged:
    #    only very old tasks beyond the same conservative stage-specific limit.
    completed_task_ids_at_cut = set(
        completed_tasks["TaskId"].dropna().astype(str).tolist()
    )
    for row in created_tasks.itertuples(index=False):
        task_id = str(row.TaskId)
        if task_id in completed_task_ids_at_cut:
            continue
        key = (str(row.RequestType), str(row.ActivityName))
        baseline = duration_baseline.get(key)
        if baseline is None:
            continue
        age_work = scheduled_work_hours(row.ts, CUTOFF)
        threshold = 3.0 * baseline["p99"]
        if age_work > threshold:
            age_calendar_days = (CUTOFF - row.ts).total_seconds() / 86400.0
            add(
                row.ProcessInstanceId,
                "Давно открытое задание",
                f"TaskId={task_id}, «{row.ActivityName}», создано {iso(row.ts)}; закрытия до заявленного среза "
                f"{iso(CUTOFF)} в журнале нет. Нижняя граница возраста на срезе: {age_calendar_days:.1f} дней "
                f"и {age_work:.1f} ч рабочего календаря. Для типа {row.RequestType} Q99 закрытых заданий="
                f"{baseline['p99']:.2f} ч; порог 3×Q99={threshold:.2f} ч. Открытость сама по себе не считается "
                "нарушением; здесь основание — экстремальный возраст задания.",
            )

    # 8) Exceptionally many valid return/rework loops: review-only, not a rule breach.
    #    Five is a transparent empirical breakpoint: 119 processes have one return,
    #    no processes have 2-4, and eight have 5-8.
    for pid, group in in_scope.groupby("ProcessInstanceId", sort=True):
        tasks = group[group["EventType"] == "task_completed"]
        returns = tasks[
            (tasks["ActivityName"] == "Согласование руководителем")
            & (tasks["Result"] == "return")
        ]
        if len(returns) >= 5:
            result = process_result.get(str(pid), "open at cut")
            add(
                pid,
                "Много циклов возврата — ручная проверка",
                f"Руководитель вернул заявку на доработку {len(returns)} раз (EventIndex: "
                f"{', '.join(str(int(i)) for i in returns['EventIndex'])}); по журналу каждый возврат проходил "
                f"через доработку и повторную проверку, итог={result}. Цикл разрешён бизнес-схемой, но 5–8 "
                "возвратов — крайний вариант относительно обычного одного возврата; проверьте причины повторных возвратов. "
                "Это кандидат на ручную проверку, не доказанное нарушение.",
            )

    # 9) Auditor checks are allowed, so rarity alone is not treated as a breach.
    #    Include only as an explicitly review-only item because the log has no reason.
    for pid, group in in_scope.groupby("ProcessInstanceId", sort=True):
        audit = group[
            (group["EventType"] == "task_completed")
            & (group["ActivityName"] == "Внеплановая проверка")
        ].sort_values("EventIndex")
        if not audit.empty:
            indexes = ", ".join(str(int(i)) for i in audit["EventIndex"])
            roles = ", ".join(sorted(set(str(r) for r in audit["Role"].dropna())))
            add(
                pid,
                "Внеплановый аудит — запросить обоснование",
                f"В процессе зарегистрированы задания «Внеплановая проверка» (количество: {len(audit)}, EventIndex {indexes}), "
                f"Role={roles}. Такая проверка допустима и не объявляется нарушением из-за редкости; в журнале нет "
                "бизнес-причины/основания, поэтому её следует сверить с материалами контроля.",
            )

    # One row per process/type, sorted deterministically. Avoid exact duplicates.
    output = pd.DataFrame(anomalies, columns=["ProcessInstanceId", "AnomalyType", "Explanation"])
    output = output.drop_duplicates(subset=["ProcessInstanceId", "AnomalyType", "Explanation"])
    output = output.sort_values(["ProcessInstanceId", "AnomalyType"]).reset_index(drop=True)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Input: {source}")
    print(f"Events: {len(df)}; processes: {df['ProcessInstanceId'].nunique()}")
    print(f"Rows after declared cutoff: {len(post_cut)} in {post_cut['ProcessInstanceId'].nunique()} processes")
    print(f"Anomaly rows: {len(output)}; unique processes: {output['ProcessInstanceId'].nunique()}")
    if not output.empty:
        print("Rows by AnomalyType:")
        print(output["AnomalyType"].value_counts().sort_index().to_string())
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()
