-- llm-gateway schema 迁移 003：llm_usage_logs 增加 leaf_model 列
-- 目的：「一切皆模型」（docs/llm-gateway/philosophy-everything-is-a-model.md）日志落地：
--        记录请求实际对应的叶子模型名（如 oc/dsv4f、ark-jiangyj/dsv4f），而非仅初始名(model_name)
--        + 物理通道(upstream_id)。upstream_id 保留（成本/通道诊断用），leaf_model 表达叶子模型语义。
-- 2026-08-20 待执行；新环境部署需先执行本迁移再启网关
ALTER TABLE default.llm_usage_logs ADD COLUMN leaf_model VARCHAR(191) NULL DEFAULT NULL AFTER upstream_id;
