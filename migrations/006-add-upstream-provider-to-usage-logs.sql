-- llm-gateway schema 迁移 006：llm_usage_logs 增加 upstream_provider 列
-- 目的：记录实际服务请求的上游供应商（Alibaba / PrimeIntellect / DeepInfra / Together ...）。
--       来源是 OpenRouter 在「带 usage 的末帧」顶层返回的 provider 字段，随流式响应顺带拿到，
--       零额外请求、零额外延迟。leaf_model 只表达叶子（or/dsv4f），无法区分 OR 内部是哪一家。
-- 用途：按供应商维度统计 TTFT / TPS / 成本，支撑按上游而不是按叶子做路由决策。
-- 2026-11-19；新环境部署需先执行本迁移再启网关。
ALTER TABLE default.llm_usage_logs
  ADD COLUMN upstream_provider VARCHAR(64) NULL DEFAULT NULL AFTER leaf_model;
