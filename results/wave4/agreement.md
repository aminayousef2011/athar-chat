# Annotation agreement (second native speaker (by the author's account), 2026-12-03)

Items compared: 107

| Field | n | Agreement | Cohen's κ | Reading |
|---|---|---|---|---|
| intent | 107 | 100.0% | 1.000 | almost perfect |
| route | 107 | 100.0% | 1.000 | almost perfect |
| target `date` (present/absent) | 107 | 100.0% | 1.000 | almost perfect |
| target `time` (present/absent) | 107 | 99.1% | 0.955 | almost perfect |
| target `am_pm` (present/absent) | 107 | 100.0% | 1.000 | almost perfect |
| target `past` (present/absent) | 107 | 100.0% | 1.000 | almost perfect |
| target `reminder_text` (present/absent) | 107 | 100.0% | 1.000 | almost perfect |
| unsupported_reason (both unsupported) | 10 | 100.0% | 1.000 | almost perfect |
| target set (both CLARIFY) | 49 | 98.0% | | |
| datetime (both ACT) | 48 | 100.0% | | |
| reminder text (both ACT reminders) | 40 | 100.0% | | |

**intent confusion** (rows: gold, columns: annotator)

| | create_reminder | create_alarm | unsupported |
|---|---|---|---|
| create_reminder | 84 | 0 | 0 |
| create_alarm | 0 | 13 | 0 |
| unsupported | 0 | 0 | 10 |

**route confusion** (rows: gold, columns: annotator)

| | ACT | CLARIFY | ABSTAIN |
|---|---|---|---|
| ACT | 48 | 0 | 0 |
| CLARIFY | 0 | 49 | 0 |
| ABSTAIN | 0 | 0 | 10 |

**Label disagreements** (intent/route/targets)

| id | gold | annotator |
|---|---|---|
| c116-b-w405 | create_reminder/CLARIFY/reminder_text | create_reminder/CLARIFY/time,reminder_text |
