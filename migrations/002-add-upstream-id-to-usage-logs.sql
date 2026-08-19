-- llm-gateway schema 迁移 002：llm_usage_logs 增加 upstream_id 列
-- 目的：dsv4f 统一路由时，记录实际路由到的终端上游（oc-dsv4f / ark-coding-plan 等），而非仅逻辑模型名
-- 2026-08-19 已执行；新环境部署需先执行本迁移再启网关
ALTER TABLE default.llm_usage_logs ADD COLUMN upstream_id VARCHAR(191) NULL DEFAULT NULL AFTER model_name;
