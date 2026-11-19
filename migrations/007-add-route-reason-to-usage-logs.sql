-- llm-gateway schema 迁移 007：llm_usage_logs 增加 route_reason 列
-- 目的：记录叶子选择的原因，来自 routing.choose() 的返回值：
--   affinity（会话亲和命中）/ score=0.830（评分排序）/ all-cooled-fallback（全部冷却后的兜底）。
-- 用途：验证时段策略是否真的生效（不能只看落点，要看“为什么”）。
-- 2026-11-19；新环境部署需先执行本迁移再启网关。
ALTER TABLE default.llm_usage_logs
  ADD COLUMN route_reason VARCHAR(64) NULL DEFAULT NULL AFTER upstream_provider;
