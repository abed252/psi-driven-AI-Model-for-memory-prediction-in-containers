#!/usr/bin/env bash
# Record the host facts that change memory/OOM behavior, as JSON on stdout.
#   scripts/record_host_env.sh > artifacts/reports/host_env_$(date +%Y%m%d-%H%M%S).json
set -euo pipefail

read_file() { cat "$1" 2>/dev/null | tr -d '\n' || echo "unavailable"; }
sysctl_val() { sysctl -n "$1" 2>/dev/null || echo "unavailable"; }

cat <<EOF
{
  "recorded_at": "$(date -Iseconds)",
  "hostname": "$(hostname)",
  "kernel": "$(uname -r)",
  "arch": "$(uname -m)",
  "os": "$(. /etc/os-release && echo "$PRETTY_NAME")",
  "cpus": $(nproc),
  "mem_total_kib": $(awk '/MemTotal/ {print $2}' /proc/meminfo),
  "swap_total_kib": $(awk '/SwapTotal/ {print $2}' /proc/meminfo),
  "swap_devices": "$(swapon --noheadings --show=NAME,TYPE,SIZE 2>/dev/null | tr '\n' ';')",
  "vm_swappiness": "$(sysctl_val vm.swappiness)",
  "vm_overcommit_memory": "$(sysctl_val vm.overcommit_memory)",
  "vm_min_free_kbytes": "$(sysctl_val vm.min_free_kbytes)",
  "vm_watermark_scale_factor": "$(sysctl_val vm.watermark_scale_factor)",
  "thp_enabled": "$(read_file /sys/kernel/mm/transparent_hugepage/enabled)",
  "thp_defrag": "$(read_file /sys/kernel/mm/transparent_hugepage/defrag)",
  "zswap_enabled": "$(read_file /sys/module/zswap/parameters/enabled)",
  "mglru_enabled": "$(read_file /sys/kernel/mm/lru_gen/enabled)",
  "systemd_oomd": "$(systemctl is-active systemd-oomd 2>/dev/null || true)",
  "earlyoom": "$(systemctl is-active earlyoom 2>/dev/null || true)",
  "docker_version": "$(docker version --format '{{.Server.Version}}' 2>/dev/null || echo unavailable)",
  "docker_cgroup_driver": "$(docker info --format '{{.CgroupDriver}}' 2>/dev/null || echo unavailable)",
  "cgroup_fs": "$(stat -fc %T /sys/fs/cgroup)"
}
EOF
