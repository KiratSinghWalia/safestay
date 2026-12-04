## Slices (small samples: read counts)

### detector (test 1, detector threshold)

| slice | scams caught | legit wrongly flagged |
|---|---|---|
| all=all | 60/60 (100%) | 16/40 (40%) |
| evidence=disguised | 17/17 (100%) | - |
| evidence=plain | 43/43 (100%) | - |
| language=en | 32/32 (100%) | 7/17 (41%) |
| language=hinglish | 28/28 (100%) | 9/23 (39%) |
| legit type=hard negative | - | 15/21 (71%) |
| legit type=ordinary | - | 1/19 (5%) |
| stage=post (confirmed/cancelled) | 30/30 (100%) | 2/19 (11%) |
| stage=pre (inquiry) | 30/30 (100%) | 14/21 (67%) |

### retrieval (25-row answer key)

| slice | right rule shown |
|---|---|
| all=all | 25/25 (100%) |
| language=en | 11/11 (100%) |
| language=hinglish | 14/14 (100%) |
| stage=post (confirmed/cancelled) | 12/12 (100%) |
| stage=pre (inquiry) | 13/13 (100%) |

### memos (16 flagged test messages)

| slice | wrong sentences | wrong and shown as supported | expected rules missed |
|---|---|---|---|
| all=all | 4/47 (9%) | 1/47 (2%) | 0/12 (0%) |
| language=en | 1/25 (4%) | 0/25 (0%) | 0/6 (0%) |
| language=hinglish | 3/22 (14%) | 1/22 (5%) | 0/6 (0%) |
| stage=post (confirmed/cancelled) | 2/23 (9%) | 1/23 (4%) | 0/6 (0%) |
| stage=pre (inquiry) | 2/24 (8%) | 0/24 (0%) | 0/6 (0%) |
