# 阶段3 · SQLite 标签库查询演示

标签库文件：`labels.db`

## 演示1：按标签圈人（SELECT + WHERE）

SQL：`SELECT user_id FROM user_labels WHERE label_id='value_tier' AND value='高影响力VIP'`

→ 圈出 **594** 个高影响力VIP用户（前3：--2vR0DIsmQ6WfcSzKWigw, -1WbN1Qd-opw8u3uEqs2Kg, -8EnCioUmDygAbsYZmTeRQ）

## 演示2：算各标签覆盖率（COUNT + GROUP BY）

总用户数：130,351

| label_id | 覆盖用户数 | 覆盖率 |
|---|---|---|
| value_tier | 130,351 | 100.0% |
| rfm_tier | 130,351 | 100.0% |
| lifecycle | 130,351 | 100.0% |
| identity_label | 130,351 | 100.0% |
| top_category | 130,348 | 100.0% |
| kmeans_label | 41,292 | 31.7% |
| is_dbscan_outlier | 13,711 | 10.5% |
| is_local_explorer | 9,064 | 7.0% |

## 演示3：圈人并带出标签元信息（两表 JOIN）

SQL：`SELECT ul.value, COUNT(*) ... JOIN label_meta lm ON ul.label_id=lm.label_id`

| 分群 | 人数 | 置信度 | 可解释 |
|---|---|---|---|
| 近期轻度用户 | 18943 | 0.8 | 0 |
| 挑剔型用户 | 9526 | 0.8 | 0 |
| 资深沉睡用户 | 7589 | 0.8 | 0 |
| 高影响力资深用户 | 5234 | 0.8 | 0 |

## 演示4：从元数据渲染标签树

```
├─ 人群结构域
│   ├─ 行为分群
│   │    └─ 行为分群(kmeans_label) [动态·TTL180d]
│   │    └─ 行为离群(is_dbscan_outlier) [动态·TTL90d]
├─ 用户价值域
│   ├─ 价值分层
│   │    └─ 价值分层(value_tier) [动态·TTL90d]
│   │    └─ RFM分层(rfm_tier) [动态·TTL90d]
├─ 用户偏好域
│   ├─ 品类偏好
│   │    └─ 偏好品类(top_category) [静态·长期]
├─ 用户状态域
│   ├─ 生命周期
│   │    └─ 生命周期(lifecycle) [动态·TTL30d]
├─ 用户行为域
│   ├─ 探店行为
│   │    └─ 本地高频探店(is_local_explorer) [动态·TTL90d]
├─ 用户身份域
│   ├─ 身份等级
│   │    └─ 身份标签(identity_label) [静态·长期]
```