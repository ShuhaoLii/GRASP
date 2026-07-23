#!/usr/bin/env bash
# run_all_datasets.sh
# 批量训练 GRASP 框架，支持所有数据集。
#
# 用法:
#   bash run_all_datasets.sh                          # 运行全部数据集
#   bash run_all_datasets.sh sd gba gla ca            # 只运行指定数据集
#   DOMAIN=traffic bash run_all_datasets.sh           # 运行某个领域
#   PHASE=2 bash run_all_datasets.sh                  # 只跑指定 phase
#   RESUME=1 bash run_all_datasets.sh                 # 跳过已有 checkpoint 的数据集
#   DRY_RUN=1 bash run_all_datasets.sh                # 只打印命令，不实际执行
#
# 环境变量:
#   PYTHON    Python 可执行文件路径   (默认: python)
#   DEVICE    训练设备               (默认: cuda)
#   PHASE     训练 phase             (默认: all ; 可选 0/1/2/3/all)
#   RESUME    =1 跳过已有 checkpoint  (默认: 0)
#   DRY_RUN   =1 只打印不执行         (默认: 0)
#   MAX_HOURS 单个数据集最长运行小时   (默认: 0=不限; >0 时超时自动跳到下一个)
#   DOMAIN    限制领域               (可选: traffic/energy/meteorology/mobile)
#             traffic=(sd gba gla ca pems03 pems04 pems07 pems08)
#             energy=(urbanev electricity)
#             meteorology=(knowair cityairq) mobile=(shanghai)

set -uo pipefail

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
PHASE="${PHASE:-all}"
RESUME="${RESUME:-0}"
DRY_RUN="${DRY_RUN:-0}"
MAX_HOURS="${MAX_HOURS:-0}"

# ── 域组定义 ──────────────────────────────────────────────────────────────────
TRAFFIC_DATASETS=(sd gba gla ca pems03 pems04 pems07 pems08)
ENERGY_DATASETS=(urbanev electricity)
METEO_DATASETS=(knowair cityairq)
MOBILE_DATASETS=(shanghai)
ALL_DATASETS=(
    "${TRAFFIC_DATASETS[@]}"
    "${ENERGY_DATASETS[@]}"
    "${METEO_DATASETS[@]}"
    "${MOBILE_DATASETS[@]}"
)

# ── 数据集选择 ────────────────────────────────────────────────────────────────
if [ $# -gt 0 ]; then
    DATASETS=("$@")
elif [ -n "${DOMAIN:-}" ]; then
    case "$DOMAIN" in
        traffic)     DATASETS=("${TRAFFIC_DATASETS[@]}") ;;
        energy)      DATASETS=("${ENERGY_DATASETS[@]}") ;;
        meteorology) DATASETS=("${METEO_DATASETS[@]}") ;;
        mobile)      DATASETS=("${MOBILE_DATASETS[@]}") ;;
        *)
            echo "[ERROR] 未知 DOMAIN='$DOMAIN'，可选: traffic / energy / meteorology / mobile"
            exit 1
            ;;
    esac
else
    DATASETS=("${ALL_DATASETS[@]}")
fi

# ── 日志目录 ──────────────────────────────────────────────────────────────────
LOG_ROOT="$BASE_DIR/logs"
RESULT_FILE="$LOG_ROOT/all_results_$(date +%Y%m%d_%H%M%S).txt"
LATEST_RESULT="$LOG_ROOT/all_results_latest.txt"
mkdir -p "$LOG_ROOT"

# ── 辅助函数 ──────────────────────────────────────────────────────────────────

# 从日志文件提取指标（兼容 macOS BSD grep 和 Linux GNU grep）
_extract() {
    local file="$1" key="$2"
    grep '\[TEST\]' "$file" 2>/dev/null | tail -1 \
        | grep -o "${key}=[0-9.]*" | cut -d= -f2 || echo "N/A"
}

# 检查数据集是否已有 phase2 或 phase3 最终 checkpoint
_has_checkpoint() {
    local ds="$1"
    local cfg="$BASE_DIR/configs/${ds}.yaml"
    # 从 yaml 读取 checkpoint_dir（简单 grep）
    local ckpt_dir
    ckpt_dir=$(grep 'checkpoint_dir' "$cfg" 2>/dev/null | head -1 \
                | sed 's/.*checkpoint_dir:[[:space:]]*//' | tr -d '"'"'" | tr -d ' ')
    # 相对路径转绝对
    [[ "$ckpt_dir" != /* ]] && ckpt_dir="$BASE_DIR/$ckpt_dir"
    # phase2 checkpoint 表示新 paper-aligned 流程已完成
    [ -f "${ckpt_dir}/grasp_phase2.pt" ] || [ -f "${ckpt_dir}/grasp_phase3_final.pt" ]
}

# ── 统计变量 ──────────────────────────────────────────────────────────────────
PASSED=()
FAILED=()
SKIPPED=()

TOTAL=${#DATASETS[@]}
IDX=0

echo "========================================================"
echo "  GRASP 批量训练"
echo "  数据集总数 : $TOTAL"
echo "  Phase      : $PHASE"
echo "  设备       : $DEVICE"
echo "  RESUME     : $RESUME"
echo "  DRY_RUN    : $DRY_RUN"
echo "  开始时间   : $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================================"
echo ""

{
echo "===== GRASP 批量训练 | $(date) ====="
echo "Phase=${PHASE} | DEVICE=${DEVICE} | RESUME=${RESUME}"
echo ""
} >> "$RESULT_FILE"

# ── 主循环 ────────────────────────────────────────────────────────────────────
for DS in "${DATASETS[@]}"; do
    IDX=$(( IDX + 1 ))
    CONFIG="$BASE_DIR/configs/${DS}.yaml"
    DS_LOG_DIR="$LOG_ROOT/${DS}"
    LOG_FILE="$DS_LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"

    DS_UPPER=$(echo "$DS" | tr '[:lower:]' '[:upper:]')

    echo "────────────────────────────────────────────────────────"
    echo "  [$IDX/$TOTAL] $DS_UPPER"
    echo "────────────────────────────────────────────────────────"

    # config 不存在则跳过
    if [ ! -f "$CONFIG" ]; then
        echo "  [SKIP] Config 不存在: $CONFIG"
        SKIPPED+=("${DS}:no_config")
        echo "SKIP  $DS_UPPER | no config" >> "$RESULT_FILE"
        continue
    fi

    # RESUME 模式：已有 checkpoint 则跳过
    if [ "$RESUME" = "1" ] && _has_checkpoint "$DS"; then
        echo "  [SKIP] 已有 checkpoint，跳过 (RESUME=1)"
        SKIPPED+=("${DS}:already_done")
        echo "SKIP  $DS_UPPER | checkpoint exists" >> "$RESULT_FILE"
        continue
    fi

    mkdir -p "$DS_LOG_DIR"

    CMD=("$PYTHON" "$BASE_DIR/main.py"
         "--config" "$CONFIG"
         "--phase"  "$PHASE"
         "--device" "$DEVICE")

    # 可选超时：MAX_HOURS>0 且系统有 timeout 命令时，超时自动终止该数据集（不影响后续）
    RUN_CMD=("${CMD[@]}")
    if [ "$MAX_HOURS" != "0" ] && command -v timeout >/dev/null 2>&1; then
        RUN_CMD=(timeout --signal=TERM --kill-after=60 "${MAX_HOURS}h" "${CMD[@]}")
        echo "  超时上限: ${MAX_HOURS}h"
    fi

    echo "  CMD: ${CMD[*]}"
    echo "  LOG: $LOG_FILE"
    echo ""

    if [ "$DRY_RUN" = "1" ]; then
        echo "  [DRY_RUN] 跳过实际执行"
        SKIPPED+=("${DS}:dry_run")
        echo "DRY   $DS_UPPER" >> "$RESULT_FILE"
        continue
    fi

    START_TS=$(date +%s)

    # 运行训练；用 PIPESTATUS 获取真实退出码（即使有 tee 也正确）
    # 即使本次崩溃/超时也不会中断脚本（未启用 set -e），循环继续下一个数据集
    "${RUN_CMD[@]}" 2>&1 | tee "$LOG_FILE"
    EXIT_CODE="${PIPESTATUS[0]}"

    END_TS=$(date +%s)
    ELAPSED=$(( (END_TS - START_TS) / 60 ))

    MAE=$(  _extract "$LOG_FILE" "MAE")
    RMSE=$( _extract "$LOG_FILE" "RMSE")
    MAPE=$( _extract "$LOG_FILE" "MAPE")

    if [ "$EXIT_CODE" -eq 0 ]; then
        STATUS="PASS"
        PASSED+=("$DS")
        echo ""
        echo "  [PASS] $DS_UPPER 完成，耗时 ${ELAPSED} min"
        echo "         MAE=${MAE}  RMSE=${RMSE}  MAPE=${MAPE}%"
    elif [ "$EXIT_CODE" -eq 124 ] || [ "$EXIT_CODE" -eq 137 ]; then
        # 124=timeout 超时终止; 137=超时后被 SIGKILL（或 OOM 杀进程）
        STATUS="TIMEOUT(exit=${EXIT_CODE})"
        FAILED+=("${DS}:timeout")
        echo ""
        echo "  [TIMEOUT] $DS_UPPER 超过 ${MAX_HOURS}h 被终止（退出码=${EXIT_CODE}），跳到下一个"
        echo "            查看日志: $LOG_FILE"
    else
        STATUS="FAIL(exit=${EXIT_CODE})"
        FAILED+=("$DS")
        echo ""
        echo "  [FAIL] $DS_UPPER 退出码=${EXIT_CODE}，耗时 ${ELAPSED} min"
        echo "         查看日志: $LOG_FILE"
    fi

    SUMMARY="${STATUS}  $DS_UPPER | MAE=${MAE} | RMSE=${RMSE} | MAPE=${MAPE}% | ${ELAPSED}min | $(date '+%Y-%m-%d %H:%M')"
    echo "$SUMMARY" >> "$RESULT_FILE"
    echo ""
done

# ── 汇总 ─────────────────────────────────────────────────────────────────────
echo ""
echo "========================================================"
echo "  批量训练完成: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================================"
echo "  总计  : $TOTAL 个数据集"
echo "  通过  : ${#PASSED[@]}  [${PASSED[*]:-无}]"
echo "  失败  : ${#FAILED[@]}  [${FAILED[*]:-无}]"
echo "  跳过  : ${#SKIPPED[@]} [${SKIPPED[*]:-无}]"
echo ""
echo "  结果文件: $RESULT_FILE"
echo "========================================================"

{
echo ""
echo "===== 汇总 ====="
echo "通过(${#PASSED[@]}): ${PASSED[*]:-无}"
echo "失败(${#FAILED[@]}): ${FAILED[*]:-无}"
echo "跳过(${#SKIPPED[@]}): ${SKIPPED[*]:-无}"
echo "完成时间: $(date)"
} >> "$RESULT_FILE"

# 保留一份 latest 软链接方便查看
cp "$RESULT_FILE" "$LATEST_RESULT"

# 有失败则返回非零退出码
[ ${#FAILED[@]} -eq 0 ]
