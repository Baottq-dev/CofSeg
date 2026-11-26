#!/usr/bin/env bash
# Đổi và trả trạng thái máy Jetson quanh lượt đo. Chạy qua SSH (lệnh "max" tắt giao diện desktop).
#   bash edge/setup/jetson_power.sh save      # lưu chế độ công suất và trạng thái xung hiện tại
#   bash edge/setup/jetson_power.sh max       # MAXN + khoá xung tối đa + tắt giao diện desktop
#   bash edge/setup/jetson_power.sh restore   # trả về đúng trạng thái đã lưu, bật lại giao diện
#   bash edge/setup/jetson_power.sh status
set -euo pipefail
STATE_DIR="${COFSEG_STATE_DIR:-$HOME/coffeeseg/state}"
mkdir -p "$STATE_DIR"

mode_id() { sed -n 's/.*pmode:\([0-9]*\).*/\1/p' /var/lib/nvpmodel/status | sed 's/^0*//;s/^$/0/'; }

case "${1:-status}" in
  save)
    if [ -f "$STATE_DIR/nvpmodel_goc.txt" ]; then   # không ghi đè trạng thái gốc bằng trạng thái đã đổi
      echo "đã lưu từ trước: chế độ gốc $(cat "$STATE_DIR/nvpmodel_goc.txt"); không ghi đè"; exit 0
    fi
    mode_id > "$STATE_DIR/nvpmodel_goc.txt"
    sudo jetson_clocks --store "$STATE_DIR/xung_goc.conf"
    echo "đã lưu: chế độ $(cat "$STATE_DIR/nvpmodel_goc.txt"), xung -> $STATE_DIR/xung_goc.conf"
    ;;
  max)
    [ -f "$STATE_DIR/nvpmodel_goc.txt" ] || { echo "chưa lưu trạng thái gốc: chạy 'save' trước"; exit 1; }
    sudo nvpmodel -m 0          # MAXN; nếu máy hỏi khởi động lại thì đồng ý, rồi chạy lại 'max'
    sudo jetson_clocks          # khoá xung CPU, GPU, bộ nhớ ở mức tối đa, quạt tối đa
    sudo systemctl isolate multi-user.target   # tắt giao diện desktop cho tới khi 'restore' hoặc khởi động lại
    sudo nvpmodel -q
    ;;
  restore)
    sudo jetson_clocks --restore "$STATE_DIR/xung_goc.conf"
    sudo nvpmodel -m "$(cat "$STATE_DIR/nvpmodel_goc.txt")"
    sudo systemctl isolate graphical.target
    sudo nvpmodel -q
    ;;
  status)
    sudo nvpmodel -q
    sudo jetson_clocks --show | head -20
    ;;
  *) echo "dùng: save | max | restore | status"; exit 2 ;;
esac
