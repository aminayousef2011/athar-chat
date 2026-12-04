# Annotation agreement (Ibrahim, 2026-12-04)

Items compared: 107

| Field | n | Agreement | Cohen's κ | Reading |
|---|---|---|---|---|
| intent | 107 | 98.1% | 0.950 | almost perfect |
| route | 107 | 89.7% | 0.825 | almost perfect |
| target `date` (present/absent) | 107 | 89.7% | 0.467 | moderate |
| target `time` (present/absent) | 107 | 95.3% | 0.756 | substantial |
| target `am_pm` (present/absent) | 107 | 95.3% | 0.829 | almost perfect |
| target `past` (present/absent) | 107 | 97.2% | 0.809 | almost perfect |
| target `reminder_text` (present/absent) | 107 | 98.1% | 0.740 | substantial |
| unsupported_reason (both unsupported) | 10 | 100.0% | 1.000 | almost perfect |
| target set (both CLARIFY) | 45 | 75.6% | | |
| datetime (both ACT) | 41 | 90.2% | | |
| reminder text (both ACT reminders) | 33 | 93.9% | | |

**intent confusion** (rows: gold, columns: annotator)

| | create_reminder | create_alarm | unsupported |
|---|---|---|---|
| create_reminder | 82 | 0 | 2 |
| create_alarm | 0 | 13 | 0 |
| unsupported | 0 | 0 | 10 |

**route confusion** (rows: gold, columns: annotator)

| | ACT | CLARIFY | ABSTAIN |
|---|---|---|---|
| ACT | 41 | 5 | 2 |
| CLARIFY | 4 | 45 | 0 |
| ABSTAIN | 0 | 0 | 10 |

**Label disagreements** (intent/route/targets)

| id | gold | annotator |
|---|---|---|
| c031-b-w408 | create_reminder/CLARIFY/date,time | create_reminder/CLARIFY/time |
| c044-b-w403 | create_reminder/CLARIFY/time | create_reminder/CLARIFY/am_pm |
| c055-a-w401 | create_reminder/ACT/ | create_reminder/CLARIFY/am_pm |
| c057-b-w403 | create_reminder/CLARIFY/time | create_reminder/CLARIFY/date,time |
| c058-b-w401 | create_reminder/CLARIFY/am_pm | create_reminder/ACT/ |
| c062-a-w403 | create_reminder/ACT/ | unsupported/ABSTAIN/ |
| c062-b-w407 | create_reminder/CLARIFY/date,am_pm | create_reminder/CLARIFY/am_pm |
| c063-a-w404 | create_reminder/ACT/ | create_reminder/CLARIFY/time |
| c063-b-w403 | create_reminder/ACT/ | create_reminder/CLARIFY/date |
| c064-b-w402 | create_reminder/CLARIFY/date | create_reminder/CLARIFY/past |
| c068-a-w404 | create_reminder/ACT/ | create_reminder/CLARIFY/am_pm |
| c083-b-w403 | create_reminder/CLARIFY/reminder_text | create_reminder/ACT/ |
| c086-b-w403 | create_reminder/CLARIFY/time,reminder_text | create_reminder/CLARIFY/reminder_text |
| c086-b-w404 | create_reminder/CLARIFY/time,reminder_text | create_reminder/CLARIFY/reminder_text |
| c105-b-w402 | create_reminder/CLARIFY/date | create_reminder/CLARIFY/past |
| c107-b-w406 | create_reminder/CLARIFY/am_pm | create_reminder/CLARIFY/time |
| c108-a-w401 | create_reminder/ACT/ | unsupported/ABSTAIN/ |
| c114-a-w408 | create_reminder/CLARIFY/date | create_reminder/ACT/ |
| c115-b-w407 | create_reminder/CLARIFY/date | create_reminder/CLARIFY/reminder_text |
| c119-b-w403 | create_reminder/ACT/ | create_reminder/CLARIFY/date |
| c123-a-w407 | create_alarm/CLARIFY/date | create_alarm/ACT/ |
| c125-b-w402 | create_reminder/CLARIFY/date | create_reminder/CLARIFY/past |
