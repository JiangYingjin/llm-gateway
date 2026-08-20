-- llm-gateway schema 迁移 004：llm_usage_logs 移除 upstream_id 列
-- 目的：「一切皆模型」彻底落地（PROP-070）：上游层已删除，通道名不再是日志需要表达的字段——
--        leaf_model（叶子模型名）已完整表达请求落点；通道名仍可从叶子反查（CHANNELS/UPSTREAM_TO_LEAF）。
--        历史数据迁移：先 SELECT 保留请求的通道信息（如需诊断），再删列。
-- 2026-08-21 待执行；新环境部署需先执行本迁移再启网关
-- 步骤1（可选，诊断归档）：CREATE TABLE llm_usage_logs_upstream_archive AS SELECT id, request_id, upstream_id FROM default.llm_usage_logs;
ALTER TABLE default.llm_usage_logs DROP COLUMN upstream_id;
