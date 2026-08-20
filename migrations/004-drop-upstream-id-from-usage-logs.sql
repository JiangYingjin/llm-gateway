-- llm-gateway schema 迁移 004：llm_usage_logs 移除 upstream_id 列
-- 目的：「一切皆模型」彻底落地（PROP-070）：上游层已删除，通道名不再是日志需要表达的字段——
--        leaf_model（叶子模型名）已完整表达请求落点，upstream_id 冗余。
-- 注：曾尝试归档到 llm_usage_logs_upstream_archive 供诊断，经评估该表 99.6% 为 NULL 冗余、
--    通道信息已由 leaf_model 完整承载，归档表已删除，不保留。
-- 2026-08-21 已执行；新环境部署需先执行本迁移再启网关
ALTER TABLE default.llm_usage_logs DROP COLUMN upstream_id;
