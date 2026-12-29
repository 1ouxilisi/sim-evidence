# sim-evidence 私有化部署镜像
#
# 只依赖 python:3.12-slim 基础镜像，不 pip install 任何包——工具本身零第三方依赖。
# 内网构建时只需把基础镜像提前 docker load 进来，不需要访问公网。
FROM python:3.12-slim

LABEL org.opencontainers.image.title="sim-evidence" \
      org.opencontainers.image.description="仿真试验合规证据链工具（场景/用例/判定/证据/报告）" \
      org.opencontainers.image.vendor="sim-evidence" \
      org.opencontainers.image.licenses="Proprietary"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SIM_EVIDENCE_DATA=/data \
    PORT=8080

WORKDIR /opt/sim-evidence

# 代码与数据资产分层拷贝：改代码不必重建场景层（内网构建快）
COPY sim_evidence ./sim_evidence
COPY scenarios ./scenarios
COPY rules ./rules
COPY deploy ./deploy
COPY tools ./tools
COPY README.md ./

# 非 root 运行；数据卷单独授权。审计日志与产物都在 /data。
RUN groupadd -g 10001 reviewer \
 && useradd -u 10001 -g 10001 -m -s /usr/sbin/nologin reviewer \
 && mkdir -p /data/output \
 && chown -R reviewer:reviewer /data /opt/sim-evidence \
 && chmod +x /opt/sim-evidence/deploy/entrypoint.sh

USER 10001:10001

VOLUME ["/data"]
EXPOSE 8080

# 健康检查走 /healthz；审阅台没起来时容器应被判定为不健康，而不是"在跑但打不开"
HEALTHCHECK --interval=30s --timeout=3s --start-period=8s --retries=3 \
  CMD ["python3", "deploy/healthcheck.py", "--url", "http://127.0.0.1:8080/healthz"]

ENTRYPOINT ["/opt/sim-evidence/deploy/entrypoint.sh"]
CMD ["review"]
